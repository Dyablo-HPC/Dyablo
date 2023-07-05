#pragma once

#include <csignal>

#include "utils/config/ConfigMap.h"
#include "utils/monitoring/Timers.h"
#include "amr/AMRmesh.h"
#include "foreach_cell/ForeachCell.h"

#include "compute_dt/Compute_dt.h"
#include "refine_condition/RefineCondition.h"
#include "init/InitialConditions.h"
#include "io/IOManager.h"
#include "gravity/GravitySolver.h"
#include "hydro/HydroUpdate.h"
#include "particles/ParticleUpdate.h"
#include "cosmology/CosmoManager.h"
#include "amr/MapUserData.h"
#include "UserData.h"

namespace dyablo {


/**
 * Main class to run Dyablo simulation
 **/
class DyabloTimeLoop{
private:
  std::shared_ptr<AMRmesh> init_amr_mesh( ConfigMap& configMap )
  {
    AMRmesh::Parameters p = AMRmesh::parse_parameters(configMap);
    return std::make_shared<AMRmesh>( p.dim, p.dim, p.periodic, p.level_min, p.level_max, 
                                      p.coarse_grid_size );
  }
public:
  /**
   * Create ans initialize a simulation
   **/
  DyabloTimeLoop( ConfigMap& configMap )
  : m_iter_end( configMap.getValue<int>("run","nstepmax",1000) ),    
    m_t_end( configMap.getValue<real_t>("run", "tEnd", 0.0) ),
    m_nlog( configMap.getValue<int>("run", "nlog", 10) ),
    m_enable_output( configMap.getValue<bool>("run", "enable_output", true) ),
    m_output_frequency( configMap.getValue<int>("run", "output_frequency", -1) ),
    m_output_timeslice( configMap.getValue<real_t>("run", "output_timeslice", -1) ),  
    m_output_expslice( configMap.getValue<real_t>("run", "output_expslice", -1)),
    m_enable_checkpoint( configMap.getValue<bool>("run", "enable_checkpoint", true) ),
    m_checkpoint_frequency( configMap.getValue<int>("run", "checkpoint_frequency", -1) ),
    m_checkpoint_timeslice( configMap.getValue<real_t>("run", "checkpoint_timeslice", -1) ),
    m_checkpoint_expslice( configMap.getValue<real_t>("run", "checkpoint_expslice", -1)), 
    m_amr_cycle_frequency( configMap.getValue<int>("amr", "cycle_frequency", 1) ),
    m_loadbalance_frequency( configMap.getValue<int>("amr", "load_balancing_frequency", 10) ),
    m_iter_start( configMap.getValue<int>("run", "iter_start", 0) ),
    m_iter( m_iter_start ),
    m_t( configMap.getValue<real_t>("run", "tStart", 0.0) ), 
    m_cosmo_run( configMap.getValue<bool>("cosmology", "active", false) ),
    m_levelMin(configMap.getValue<int>("amr","level_min", 5)),
    bx(configMap.getValue<int>("amr", "bx", 1.0)),
    m_output_timeslice_count( m_t / m_output_timeslice),
    m_checkpoint_timeslice_count( m_t / m_checkpoint_timeslice ),
    m_communicator( GlobalMpiSession::get_comm_world() ),
    m_amr_mesh( init_amr_mesh( configMap ) ),
    m_foreach_cell( *m_amr_mesh, configMap ),
    U(configMap, m_foreach_cell),
    m_loadbalance_coherent_levels( configMap.getValue<int>("amr", "loadbalance_coherent_levels", 3) )
  {
 
    int ndim = configMap.getValue<int>("mesh", "ndim", 3);
    
    std::string gravity_solver_id = configMap.getValue<std::string>("gravity", "solver", "none");
    if( gravity_solver_id == "none" )
    {
      m_gravity_type = GRAVITY_NONE;
      this->gravity_solver = nullptr;
    }
    else
    {
      this->gravity_solver = GravitySolverFactory::make_instance( gravity_solver_id,
        configMap,
        m_foreach_cell,
        timers
      );
      // [gravity]gravity_type should be set from the instanciaion of gravity_solver
      m_gravity_type = configMap.getValue<GravityType>("gravity", "gravity_type", GRAVITY_NONE);
    }
    GravityType gravity_type = m_gravity_type;

    if (m_cosmo_run) {

      // Initialize cosmo stuff/module
      cosmo_manager = std::make_unique<CosmoManager>(configMap);

      // Adapt the timeslices/checkpoint slices to expansion factor
      m_t = cosmo_manager->expansionToTime(cosmo_manager->a_start);
      const real_t m_a = cosmo_manager->a_start;
      m_output_expslice_count = m_a / m_output_expslice;
      m_checkpoint_expslice_count = m_a / m_checkpoint_expslice;

      // Mean mass for a raw cell
      int l = int(log2(4*pow(2, m_levelMin)));
      double mass0 = 1.0/(1<<3*l);  // 1/2^(3*l)
      // Store mass0 in the configMap to access it from RefineCondition
      double m = configMap.getValue<real_t>("cosmology", "mass0", mass0);
      std::cout << "COSMO mass0=" << mass0 << std::endl;
    }

    std::string godunov_updater_id = configMap.getValue<std::string>("hydro", "update", "HydroUpdate_hancock");
    this->has_mhd = godunov_updater_id.find("MHD") != std::string::npos;
    this->godunov_updater = HydroUpdateFactory::make_instance( godunov_updater_id,
      configMap,
      this->m_foreach_cell,
      timers
    );

    std::string particle_position_updater_id = configMap.getValue<std::string>("particles", "update_position", "ParticleUpdate_PIC_move");
    this->particle_position_updater = ParticleUpdateFactory::make_instance( particle_position_updater_id,
      configMap,
      this->m_foreach_cell,
      timers
    );

    std::string particle_update_density_id = configMap.getValue<std::string>("particles", "update_density", "ParticleUpdate_PIC_density");
    this->particle_update_density = ParticleUpdateFactory::make_instance( particle_update_density_id,
      configMap,
      this->m_foreach_cell,
      timers
    );

    std::string mapUserData_id = configMap.getValue<std::string>("amr", "remap", "MapUserData_mean");
    this->mapUserData = MapUserDataFactory::make_instance( mapUserData_id,
      configMap,
      this->m_foreach_cell,
      timers
    );

    std::string iomanager_id = configMap.getValue<std::string>("output", "backend", "IOManager_hdf5");
    this->io_manager = IOManagerFactory::make_instance( iomanager_id,
      configMap,
      m_foreach_cell,
      timers
    );

    std::string iomanager_checkpoint_id = configMap.getValue<std::string>("output", "checkpoint", "IOManager_checkpoint");
    this->io_manager_checkpoint = IOManagerFactory::make_instance( iomanager_checkpoint_id,
      configMap,
      m_foreach_cell,
      timers
    );

    std::string compute_dt_id = configMap.getValue<std::string>("dt", "dt_kernel", "Compute_dt_generic");
    this->compute_dt = Compute_dtFactory::make_instance( compute_dt_id,
      configMap,
      m_foreach_cell, 
      timers
    );

    std::string refine_condition_id = configMap.getValue<std::string>("amr", "markers_kernel", "RefineCondition_second_derivative_error");
    this->refine_condition = RefineConditionFactory::make_instance( refine_condition_id,
      configMap,
      m_foreach_cell,
      timers
    );

    // Get initial conditions id
    std::string init_id = configMap.getValue<std::string>("hydro", "problem", "unknown");

    int rank = m_communicator.MPI_Comm_rank();
    if (rank==0) {
      std::cout << "##########################" << "\n";
      std::cout << "Godunov updater    : " << godunov_updater_id << std::endl;
      std::cout << "IO Manager         : " << iomanager_id << std::endl;
      std::cout << "Gravity solver     : " << gravity_solver_id << std::endl;
      std::cout << "Initial conditions : " << init_id << std::endl;
      std::cout << "Refine condition   : " << refine_condition_id << std::endl;
      std::cout << "Compute dt         : " << compute_dt_id << std::endl;
      std::cout << "##########################" << std::endl;
    }

    // Initialize cells
    {
      // test if we are performing a re-start run (default : false)
      bool restartEnabled = configMap.getValue<bool>("run","restart_enabled", false);

      std::string init_name = restartEnabled ? "restart" : init_id;
      std::unique_ptr<InitialConditions> initial_conditions =
        InitialConditionsFactory::make_instance(init_id, 
          configMap,
          m_foreach_cell,
          timers);

      initial_conditions->init( U );

    }
 

    std::ofstream out_ini("last.ini" );
    configMap.output( out_ini );       
  }

  static int interrupted;
  static void interrupt_handler( int sig )
  {
    if( !interrupted )
    {
      std::cout << "Signal " << sig << " : ending simulation..." << std::endl;
      interrupted = true;
    }
    else
    {
      std::cout << "Signal " << sig << " : killing simulation!" << std::endl;
      raise(SIGABRT);
    }
  }

  /**
   * Run the simulation for multiple timesteps until a stop condition is met
   **/
  void run()
  {
    timers.get("Total").start();

    // Stop simulation when recieving SIGINT 
    // NOTE : mpirun catches SIGINT and forwards SIGTERM to child process
    // NOTE : scancel sends SIGTERM by default, you can use 'scancel -s INT'
    signal( SIGINT, interrupt_handler );
    bool finished = false;
    while( !finished )
    {
      step();
      m_iter++;
      int any_interrupted;
      m_communicator.MPI_Allreduce(&interrupted, &any_interrupted, 1, MpiComm::MPI_Op_t::LOR);

      bool cosmo_ended = (m_cosmo_run ? cosmo_manager->isRunFinished(m_t) : false);
      finished = ( !m_cosmo_run && m_t_end > 0 && m_t >= (m_t_end - 1e-14) ) // End if physical time exceeds end time
              || (  cosmo_ended )                                            // End if expansion factor exceeds end-expansion factor
              || (  m_iter_end > 0 && m_iter >= m_iter_end )                 // Or if iter count exceeds maximum iter count
              || any_interrupted;
    }
    signal( SIGINT, SIG_DFL );

    // Always output after last iteration
    timers.get("outputs").start();
    real_t t_proxy = (m_cosmo_run ? cosmo_manager->timeToExpansion(m_t) : m_t);
    if( m_enable_output )
      io_manager->save_snapshot(U, m_iter, t_proxy);
    timers.get("outputs").stop();
    timers.get("checkpoint").start();
    if( m_enable_checkpoint )
      io_manager_checkpoint->save_snapshot(U, m_iter, t_proxy);
    timers.get("checkpoint").stop();

    timers.get("Total").stop();

    int rank = m_communicator.MPI_Comm_rank();
    if ( rank == 0 ) 
    {
      std::cout << "Final " 
                << (m_cosmo_run ? "expansion factor" : "time")
                << " is " << (m_cosmo_run ? cosmo_manager->timeToExpansion(m_t) : m_t);
      if(m_cosmo_run) std::cout << " z=" << 1/(cosmo_manager->timeToExpansion(m_t))-1;
      std::cout << std::endl;
      timers.print();

      // Todo : count cell updates
      //real_t t_tot   = timers.get("total").elapsed(Timers::Timer::Elapsed_mode_t::ELAPSED_CPU);
      // printf("Perf             : %5.3f number of Mcell-updates/s\n",
      //       1.0 * m_total_num_cell_updates * (bx*by*bz) / t_tot * 1e-6);

      // printf("Total number of cell-updates : %ld\n",
      //       m_total_num_cell_updates * (bx*by*bz));
    }

  }

  /**
   * Run one timestep of the simulation
   **/
  void step()
  { 
    const real_t m_a = (m_cosmo_run ? cosmo_manager->timeToExpansion(m_t) : 0.0);
    const real_t t_proxy = (m_cosmo_run ? m_a : m_t);

    // Write output files
    {
      timers.get("outputs").start();
      // Always output first iteration
      bool first_iter = (m_iter == m_iter_start);
      // Output at fixed frequency set by 'm_output_frequency'
      bool frequency_trigger = ( m_output_frequency > 0 && m_iter % m_output_frequency == 0 );
      // Output at fixed physical time interval 'm_output_timeslice'
      bool timeslice_trigger = ( m_output_timeslice > 0 && (m_t - m_output_timeslice*m_output_timeslice_count) >= m_output_timeslice );      
      if( timeslice_trigger )
        m_output_timeslice_count++;   
      // Output at fixed expansion factor interval 'm_output_expslice'
      bool expslice_trigger = ( m_cosmo_run && m_output_expslice > 0 && (m_a - m_output_expslice*m_output_expslice_count) >= m_output_expslice );
      if( expslice_trigger )
        m_output_expslice_count++;

      if( m_enable_output && (first_iter || frequency_trigger || timeslice_trigger || expslice_trigger) )
      {
        int rank = m_communicator.MPI_Comm_rank();
        if( rank == 0 )
        {
          
          std::cout << "Output results at";
          if (m_cosmo_run)
            std::cout << " expansion factor a=" << m_a;
          else
            std::cout << " time t=" << m_t;
          std::cout << " step " << m_iter << std::endl;
        }
        io_manager->save_snapshot(U, m_iter, t_proxy);
      }
      timers.get("outputs").stop();
    }

    // Write checkpoint
    {
      timers.get("checkpoint").start();
      // Output at fixed frequency set by 'm_output_frequency'
      bool frequency_trigger = ( m_checkpoint_frequency > 0 && m_iter % m_checkpoint_frequency == 0 );
      // Output at fixed physical time interval 'm_output_timeslice'
      bool timeslice_trigger = ( m_checkpoint_timeslice > 0 && (m_t - m_checkpoint_timeslice*m_checkpoint_timeslice_count) >= m_checkpoint_timeslice );
      if( timeslice_trigger )
        m_checkpoint_timeslice_count++;        
      // Output at fixed expansion factor interval 'm_output_expslice'
      bool expslice_trigger = ( m_cosmo_run && m_checkpoint_expslice > 0 && (m_a - m_checkpoint_expslice*m_checkpoint_expslice_count) >= m_checkpoint_expslice );
      if( expslice_trigger )
        m_checkpoint_expslice_count++;

      if( m_enable_checkpoint && (frequency_trigger || timeslice_trigger || expslice_trigger) )
      {
        int rank = m_communicator.MPI_Comm_rank();
        if( rank == 0 )
        {
          std::cout << "Checkpoint at ";
          if (m_cosmo_run)
            std::cout << " expansion factor a=" << m_a;
          else
            std::cout << " time t=" << m_t;
          std::cout << " step " << m_iter << std::endl;
        }
        io_manager_checkpoint->save_snapshot(U, m_iter, t_proxy);
      }
      timers.get("checkpoint").stop();
    }

    // Compute new dt
    real_t dt = 0;    
    {
      timers.get("dt").start();
      real_t dt_local = compute_dt->compute_dt(U);
      real_t dt_cosmo = (m_cosmo_run ? cosmo_manager->compute_cosmo_dt(m_a) : std::numeric_limits<real_t>::max());
      dt_local = std::min(dt_local, dt_cosmo);

      int rank = m_communicator.MPI_Comm_rank();
      if( rank == 0 )
        {
	     std::cout << "COSMO : iter=" << m_iter <<" t=" << m_t << " dtlocal=" << dt_local << " dtcosmo=" 
		    << dt_cosmo << " aexp=" << cosmo_manager->timeToExpansion(m_t) << " z=" << 1/(cosmo_manager->timeToExpansion(m_t))-1  <<std::endl;
	}

      m_communicator.MPI_Allreduce(&dt_local, &dt, 1, MpiComm::MPI_Op_t::MIN);

      // correct dt if end of simulation
      if (m_t_end > 0 && m_t + dt > m_t_end) {
        dt = m_t_end - m_t;
      }

      timers.get("dt").stop();
    }

    // Log iteration    
    { // Todo make a logger
      int rank = m_communicator.MPI_Comm_rank();
      if( rank == 0 && m_iter % m_nlog == 0 ) {
        if (m_cosmo_run)
          printf("time step=%7d (dt=% 10.8f a=% 10.8f t=% 10.8f)\n", 
                 m_iter, dt, m_a, m_t);
        else
          printf("time step=%7d (dt=% 10.8f t=% 10.8f)\n",m_iter, dt, m_t);
      }
    }

    GhostCommunicator ghost_comm(m_amr_mesh, m_communicator);

    // Update ghost cells
    // TODO use a timer INSIDE exchange_ghosts()?
    timers.get("MPI ghosts").start();
    U.exchange_ghosts( ghost_comm );
    timers.get("MPI ghosts").stop();

    U.new_fields({"rho_next", "e_tot_next", "rho_vx_next", "rho_vy_next", "rho_vz_next"});
    
    // TODO automatic new fields according to kernel
    if( this->has_mhd )
      U.new_fields({"Bx_next", "By_next", "Bz_next"});
    
    if (m_gravity_type & GRAVITY_FIELD) {
      if( !U.has_field("gx") )
        U.new_fields({"gx", "gy", "gz"});
      if( !U.has_field("gphi") )
        U.new_fields({"gphi"});
    }

    // Update gravity
    if( gravity_solver )
    {
      U.new_fields({"rho_g"});
      particle_update_density->update( U, dt );

      gravity_solver->update_gravity_field(U, m_t);

      // Restore rho before projection
      U.move_field("rho_bak", "rho_g");
    }
    
    // Move particles
    {
      particle_position_updater->update( U, dt );
      U.distributeParticles("particles");
    }

    // Update hydro
    godunov_updater->update( U, dt );

    m_t += dt;

    U.move_field( "rho", "rho_next" ); 
    U.move_field( "e_tot", "e_tot_next" ); 
    U.move_field( "rho_vx", "rho_vx_next" ); 
    U.move_field( "rho_vy", "rho_vy_next" ); 
    U.move_field( "rho_vz", "rho_vz_next" );
    if( this->has_mhd )
    {
      U.move_field( "Bx", "Bx_next" ); 
      U.move_field( "By", "By_next" ); 
      U.move_field( "Bz", "Bz_next" );
    }
    
    if (m_gravity_type & GRAVITY_FIELD)
    {
      // U.delete_field("gx");
      // U.delete_field("gy");
      // U.delete_field("gz");
    }    

    // AMR cycle
    {
      if( m_amr_cycle_frequency > 0 && ( (m_iter % m_amr_cycle_frequency) == 0 ) )
      {
        timers.get("AMR").start();

        timers.get("MPI ghosts").start();
        U.exchange_ghosts( ghost_comm );
        timers.get("MPI ghosts").stop();

        timers.get("AMR: Mark cells").start();
        refine_condition->mark_cells( U );
        timers.get("AMR: Mark cells").stop();

        // Backup old mesh
        mapUserData->save_old_mesh();

        timers.get("AMR: adapt").start();
        // 1. adapt mesh with mapper enabled
        m_amr_mesh->adapt(true);
        // Verify that adapt() doesn't need another iteration
        assert(m_amr_mesh->check21Balance());
        assert(!m_amr_mesh->checkToAdapt());        
        timers.get("AMR: adapt").stop();

        // Resize and fill U with copied/interpolated/extrapolated data
        timers.get("AMR: remap userdata").start();
        
        //TODO
        //std::cout << "Resize U after remap : " << DataArrayBlock::required_allocation_size(U2.U.extent(0), U2.U.extent(1), U2.U.extent(2)) * (2/1e6) 
        //    << " -> " << DataArrayBlock::required_allocation_size(U2.U.extent(0), U2.U.extent(1), m_amr_mesh->getNumOctants()) * (2/1e6) << " MBytes" << std::endl;

        mapUserData->remap( U );

        timers.get("AMR: remap userdata").stop();

        timers.get("AMR").stop();
      }
    }

    //Load Balancing
    {
      if( m_loadbalance_frequency > 0 && ( (m_iter % m_loadbalance_frequency) == 0 ) )
      {
        timers.get("AMR: load-balance").start();

        m_amr_mesh->loadBalance_userdata(m_loadbalance_coherent_levels, U);

        timers.get("AMR: load-balance").stop();
      }
    }    
  }

private:
  // Simulation parameters
  int m_iter_end; //! Number of iterations before ending the simulation 
  real_t m_t_end; //! Physical time to end the simulation
  int m_nlog; //! Timestep log frequency  
  bool m_enable_output; //! Enable vizualization output and output at least at beginning and end of simulation
  int m_output_frequency; //! Maximum number of iterations between outputs (does nothing if m_enable_output==false)
  double m_output_timeslice; //! Physical time interval between outputs (does nothing if m_enable_output==false)
  double m_output_expslice;  //! Expansion factor interval between outputs (does nothing if m_cosmo_run==false or m_enable_output==false)
  bool m_enable_checkpoint; //! Enable checkpoint output and output at least at beginning and end of simulation
  int m_checkpoint_frequency; //! Maximum number of iterations between checkpoints (does nothing if m_enable_output==false)
  double m_checkpoint_timeslice; //! Physical time interval between checkpoints (does nothing if m_enable_output==false)
  double m_checkpoint_expslice; //! Expansion factor interval between checkpoints (does nothing if m_cosmo_run=false or m_enable_output==false)
  
  int m_amr_cycle_frequency; //! Number of iterations between amr cycles (<= 0 is never)
  int m_loadbalance_frequency; //! Number of iterations between load balancing (<= 0 is never)
  GravityType m_gravity_type;
  
  int m_iter_start; //! First iteration (for restart)
  int m_iter; //! Current Iteration number
  real_t m_t; //! Current physical time

  // Cosmo runs
  bool m_cosmo_run; //! Are we doing a cosmo run ?
  int m_levelMin;
  int bx;

  int m_output_timeslice_count; //! Number of timeslices already written
  int m_checkpoint_timeslice_count; //! Number of timeslices already written
  int m_output_expslice_count; //! Number of expslices already written
  int m_checkpoint_expslice_count; //! Number of expslices already written

  MpiComm m_communicator;
  std::shared_ptr<AMRmesh> m_amr_mesh;
  ForeachCell m_foreach_cell;
  UserData U;
  int m_loadbalance_coherent_levels;
  
  using CellArray = ForeachCell::CellArray_global_ghosted;

  std::unique_ptr<Compute_dt> compute_dt;
  std::unique_ptr<RefineCondition> refine_condition;
  std::unique_ptr<HydroUpdate> godunov_updater;
  bool has_mhd; // TODO : remove this
  std::unique_ptr<ParticleUpdate> particle_position_updater, particle_update_density;
  std::unique_ptr<MapUserData> mapUserData;
  std::unique_ptr<IOManager> io_manager, io_manager_checkpoint;
  std::unique_ptr<GravitySolver> gravity_solver;
  std::unique_ptr<CosmoManager> cosmo_manager;

  Timers timers;
};

int DyabloTimeLoop::interrupted = false;


} // namespace dyablo
