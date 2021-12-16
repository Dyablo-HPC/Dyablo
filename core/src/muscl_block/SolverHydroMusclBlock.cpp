/**
 * \file SolverHydroMusclBlock.cpp
 *
 * \author Pierre Kestener
 */
#include <string>
#include <cstdio>
#include <cstdbool>
#include <sstream>
#include <fstream>
#include <algorithm>

#include "shared/HydroParams.h"

#include "shared/SimpleVTKIO.h"

#include "muscl_block/SolverHydroMusclBlock.h"

// Init conditions functors
#include "muscl_block/init/InitialConditions.h"

// Compute functors
#include "muscl_block/ComputeDtHydroFunctor.h"
#include "muscl_block/ConvertToPrimitivesHydroFunctor.h"
#include "muscl_block/MarkOctantsHydroFunctor.h"

// // compute functor for low Mach flows
// #include "muscl_block/UpdateRSSTHydroFunctor.h"

// Block data related functors
#include "muscl_block/CopyInnerBlockCellData.h"
#include "muscl_block/CopyGhostBlockCellData.h"
#include "shared/mpi/GhostCommunicator.h"

#include "muscl_block/MapUserData.h"
#include "muscl_block/gravity/GravitySolver.h"

//#include "shared/mpiBorderUtils.h"

namespace dyablo { namespace muscl_block {

// =======================================================
// ==== CLASS SolverHydroMusclBlock IMPL =================
// =======================================================

void SolverHydroMusclBlock::init_tracers()
{
  // TODO : properly initialize with useful data
  int Nx=10, Ny=10, Nz=10;
  real_t L = 1.0;
  int Ntracers = Nx*Ny*Nz;
  ParticleArray tracers( "Tracers", Ntracers, TRACER_VAR_COUNT );
  Kokkos::parallel_for( "Init Tracers", Ntracers,
    KOKKOS_LAMBDA( uint32_t iTracer )
  {
    real_t x = (iTracer%Nx) * (L/Nx);
    real_t y = ((iTracer/Nx)%Ny) * (L/Ny);
    real_t z = (iTracer/(Nx*Ny)) * (L/Nz);

    tracers( iTracer, PX ) = x;
    tracers( iTracer, PY ) = y;
    tracers( iTracer, PZ ) = z;
    tracers( iTracer, VX ) = L/2-x;
    tracers( iTracer, VY ) = L/2-y;
    tracers( iTracer, VZ ) = L/2-z;
    tracers( iTracer, M ) = iTracer;
  });
  this->tracer_particles = tracers;
}
// =======================================================
// =======================================================
/**
 * \brief SolverHydroMusclBlock's constructor
 */
SolverHydroMusclBlock::SolverHydroMusclBlock(HydroParams& params,
                                             ConfigMap& configMap) :
  SolverBase(params, configMap),
  U(), Uhost(), U2(), Ughost(),
  fieldMgr( FieldManager::setup(params, configMap) )
{

  solver_type = SOLVER_MUSCL_HANCOCK_BLOCK;
  
  // m_nCells = nbOcts; // TODO
  m_nDofsPerCell = 1;

  // Initial number of octants
  // User data will be reallocated after AMR mesh initialization
  uint64_t nbOcts = 1;

  /*
   * setup parameters related to block AMR
   */

  ghostWidth = params.ghostWidth;

  bx = configMap.getInteger("amr", "bx", 0);
  by = configMap.getInteger("amr", "by", 0);
  bz = configMap.getInteger("amr", "bz", 1);

  if (bx < 2*ghostWidth) {
    bx = 2*ghostWidth;
    std::cout << "WARNING: bx should be >= 2*ghostWidth. Setting bx=" << bx << std::endl;
  }
  if (by < 2*ghostWidth) {
    by = 2*ghostWidth;
    std::cout << "WARNING: by should be >= 2*ghostWidth. Setting by=" << by << std::endl;
  }
  if (params.dimType == THREE_D and bz < 2*ghostWidth) {
    bz = 2*ghostWidth;
    std::cout << "WARNING: bz should be >= 2*ghostWidth. Setting bz=" << bz << std::endl;
  }

  bx_g = bx+2*ghostWidth;
  by_g = by+2*ghostWidth;
  bz_g = bz+2*ghostWidth;

  blockSizes[IX] = bx;
  blockSizes[IY] = by;
  blockSizes[IZ] = bz;

  blockSizes_g[IX] = bx_g;
  blockSizes_g[IY] = by_g;
  blockSizes_g[IZ] = bz_g;

  nbCellsPerOct   = params.dimType == TWO_D ? bx  *by   : bx  *by  *bz;
  nbCellsPerOct_g = params.dimType == TWO_D ? bx_g*by_g : bx_g*by_g*bz_g;

  nbOctsPerGroup = configMap.getInteger("amr", "nbOctsPerGroup", 32);

  /*
   * main data array memory allocation
   */
  int nbfields = fieldMgr.nbfields();

  U     = DataArrayBlock("U", nbCellsPerOct, nbfields, nbOcts);
  Uhost = Kokkos::create_mirror(U);
  U2    = DataArrayBlock("U2",nbCellsPerOct, nbfields, nbOcts);

  // perform init condition
  init(U);
  
  // copy U into U2
  Kokkos::deep_copy(U2,U);

  // Particles initializtaion
  init_tracers();

  // compute initialize time step
  compute_dt();

  int myRank=params.myRank;

  //std::string godunov_updater_id = "MusclBlockUpdate_legacy";
  std::string godunov_updater_id = this->configMap.getString("hydro", "update", "MusclBlockUpdate_generic");
  std::string iomanager_id = this->configMap.getString("output", "backend", "IOManager_hdf5");

  if (myRank==0) {
    std::cout << "##########################" << "\n";
    std::cout << "Solver is " << m_solver_name << "\n";
    std::cout << "Godunov updater is " << godunov_updater_id << std::endl;
    std::cout << "Problem (init condition) is " << m_problem_name << "\n";
    std::cout << "##########################" << "\n";
    
    float Udata_mem_size = DataArrayBlock::required_allocation_size( U.extent(0), U.extent(1), U.extent(2) ) * (2 / 1e6) ;

    // print parameters on screen
    params.print();
    std::cout << "##########################" << "\n";
    std::cout << "Memory requested (U + U2) : " << Udata_mem_size << " MBytes\n"; 
    std::cout << "##########################" << "\n";
  }

  this->godunov_updater = MusclBlockUpdateFactory::make_instance( godunov_updater_id,
    configMap,
    params,
    *amr_mesh, 
    fieldMgr.get_id2index(),
    bx, by, bz,
    timers
  );

  this->io_manager = IOManagerFactory::make_instance( iomanager_id,
    configMap,
    params,
    *amr_mesh, 
    fieldMgr.get_id2index(),
    bx, by, bz,
    timers
  );

} // SolverHydroMusclBlock::SolverHydroMusclBlock

// =======================================================
// =======================================================
/**
 *
 */
SolverHydroMusclBlock::~SolverHydroMusclBlock()
{

#ifdef DYABLO_USE_HDF5
  //delete hdf5_writer;
#endif // DYABLO_USE_HDF5

} // SolverHydroMusclBlock::~SolverHydroMusclBlock

// =======================================================
// =======================================================
void SolverHydroMusclBlock::resize_solver_data()
{
  int nbfields = fieldMgr.nbfields();

  size_t U_size_old = DataArrayBlock::required_allocation_size( U.extent(0), U.extent(1), U.extent(2) );
  size_t U_size_new = DataArrayBlock::required_allocation_size( nbCellsPerOct, nbfields, amr_mesh->getNumOctants() );
  std::cout << "Resize U+U2 : " << 2*U_size_old * (2/1e6) << " -> " << U_size_new * (2/1e6) << " MBytes" << std::endl;

  Kokkos::realloc(U, nbCellsPerOct, nbfields, amr_mesh->getNumOctants());
  Kokkos::realloc(U2, nbCellsPerOct, nbfields, amr_mesh->getNumOctants());
  Kokkos::realloc(Uhost, nbCellsPerOct, nbfields, amr_mesh->getNumOctants());
  // Remember that all other array are fixed sized - nbOctsPerGroup

} // SolverHydroMusclBlock::resize_solver_data

// =======================================================
// =======================================================
void SolverHydroMusclBlock::init_restart(DataArrayBlock Udata)
{

  // TODO
  
} // SolverHydroMusclBlock::init_restart

// =======================================================
// =======================================================
void SolverHydroMusclBlock::init(DataArrayBlock Udata)
{

  // test if we are performing a re-start run (default : false)
  bool restartEnabled = configMap.getBool("run","restart_enabled", false);

  std::string init_name = restartEnabled ? "restart" : m_problem_name;

  InitialConditionsFactory::make_instance(init_name)->init(this);
  Kokkos::deep_copy(U2,U);

} // SolverHydroMusclBlock::init

// =======================================================
// =======================================================
void SolverHydroMusclBlock::do_amr_cycle()
{

  timers.get("AMR").start();

  LightOctree lmesh_old = amr_mesh->getLightOctree();

  /*
   * Following steps:
   *
   * 1. MPI synchronize user data to update ghost cell values
   * 2. mark cell for refinement / coarsening (requiring up to date ghost)
   * 3. adapt mesh
   * 4. remap user data to the new mesh
   * 5. load balance mesh and user data
   */

  // 1. User data communication / fill ghost data, ghost data
  //    may be needed, e.g. if refine/coarsen condition is a gradient
  synchronize_ghost_data(UserDataCommType::UDATA);
  
  // 2. mark cell for refinement / coarsening + adapt mesh
  mark_cells();

  // 3. adapt mesh + re-compute connectivity
  adapt_mesh();

  // 4. map data to new data array
  timers.get("AMR: map userdata").start();

  std::cout << "Reallocate U + U2 after remap : " << DataArrayBlock::required_allocation_size(U2.extent(0), U2.extent(1), U2.extent(2)) * (2/1e6) 
            << " -> " << DataArrayBlock::required_allocation_size(U2.extent(0), U2.extent(1), amr_mesh->getNumOctants()) * (2/1e6) << " MBytes" << std::endl;
  MapUserDataFunctor::apply( lmesh_old, amr_mesh->getLightOctree(), configMap, blockSizes,
                      U2, Ughost, U );

  // now U contains the most up to date data after mesh adaptation
  // we can resize U2 for the next time-step
  Kokkos::realloc(U2, U.extent(0), U.extent(1), U.extent(2));
  
  timers.get("AMR: map userdata").stop();

  timers.get("AMR").stop();

} // SolverHydroMusclBlock::do_amr_cycle

// =======================================================
// =======================================================
void SolverHydroMusclBlock::do_load_balancing()
{

  timers.get("AMR").start();
  
  // load balance
  load_balance_userdata();

  timers.get("AMR").stop();

} // SolverHydroMusclBlock::do_load_balancing

// =======================================================
// =======================================================
/**
 * Compute time step satisfying CFL condition.
 *
 * \return dt time step
 */
double SolverHydroMusclBlock::compute_dt_local()
{

  real_t dt;
  real_t invDt = ZERO_F;

  // retrieve available / allowed names: fieldManager, and field map (fm)
  // necessary to access user data
  auto fm = fieldMgr.get_id2index();

  // call device functor - compute invDt
  ComputeDtHydroFunctor::apply(amr_mesh->getLightOctree(), configMap, 
                               params, fm,
                               blockSizes, U, invDt);

  dt = params.settings.cfl/invDt;

  return dt;

} // SolverHydroMusclBlock::compute_dt_local

// =======================================================
// =======================================================
void SolverHydroMusclBlock::next_iteration_impl()
{
  int myRank=params.myRank;
  if (m_iteration % m_nlog == 0) {
    if (myRank==0) {
      printf("time step=%7d (dt=% 10.8f t=% 10.8f)\n",m_iteration,m_dt, m_t);
    }
  }
  
  // output
  if (params.enableOutput) {
    if ( should_save_solution() ) {
      
      if (myRank==0) {
	std::cout << "Output results at time t=" << m_t
		  << " step " << m_iteration
		  << " dt=" << m_dt << std::endl;
      }
      
      save_solution();
      
    } // end output
  } // end enable output
  
  // compute new dt
  timers.get("dt").start();
  compute_dt();
  timers.get("dt").stop();

  if( params.gravity_type & GRAVITY_FIELD )
  {
    std::string impl_id = this->configMap.getString("gravity", "solver", "GravitySolver_constant");
    std::unique_ptr<GravitySolver> gravity_solver = GravitySolverFactory::make_instance( impl_id,
      configMap,
      params,
      amr_mesh, 
      fieldMgr.get_id2index(),
      bx, by, bz,
      timers
    );
    gravity_solver->update_gravity_field(U, Ughost, U);
  }
  
  // perform one step integration
  godunov_unsplit(m_dt);

  // Update particle positions
  // TODO : do it properly
  {
    timers.get("Particles").start();

    ParticleArray& tracers = this->tracer_particles;
    real_t dt = this->m_dt;
    DataArrayBlock& U = this->U;
    const LightOctree& lmesh = this->amr_mesh->getLightOctree();
    auto fm = fieldMgr.get_id2index();
    real_t bx = this->bx;
    real_t by = this->by;
    real_t bz = this->bz;
    real_t xmin = params.xmin; 
    real_t ymin = params.ymin;
    real_t zmin = params.zmin; 
    real_t xmax = params.xmax; 
    real_t ymax = params.ymax;
    real_t zmax = params.zmax;
    int max_level = params.level_max;
    int ndim = 3;

    uint32_t nbParticles = tracers.extent(0);
    int mpi_size = amr_mesh->getNproc();
    Kokkos::View<uint32_t*> particle_domain( "particle_domain", nbParticles);
    Kokkos::View<int*> send_count( "send_count", mpi_size);
    Kokkos::parallel_for( "Particle domain", nbParticles,
      KOKKOS_LAMBDA( uint32_t iParticle )
    {
      real_t x = tracers(iParticle, PX);
      real_t y = tracers(iParticle, PY);
      real_t z = tracers(iParticle, PZ);
      real_t x01 = (x-xmin)/(xmax-xmin);
      real_t y01 = (y-ymin)/(ymax-ymin);
      real_t z01 = (z-zmin)/(zmax-zmin);
      assert( x01 >= 0 && x01 <= 1.0 );
      assert( y01 >= 0 && y01 <= 1.0 );
      assert( z01 >= 0 && x01 <= 1.0 );
      if( x01 == 0.0 ) x01 = nextafter(0.0, 1.0);
      if( x01 == 1.0 ) x01 = nextafter(1.0, 0.0);
      if( y01 == 0.0 ) y01 = nextafter(0.0, 1.0);
      if( y01 == 1.0 ) y01 = nextafter(1.0, 0.0);
      if( z01 == 0.0 ) z01 = nextafter(0.0, 1.0);
      if( z01 == 1.0 ) x01 = nextafter(1.0, 0.0);   
      
      int domain = lmesh.getDomainFromPos({x01,y01,z01});

      assert(domain >= 0 && domain < mpi_size);
      particle_domain(iParticle) = domain;
      Kokkos::atomic_increment( &send_count( domain ) );
    });

    Kokkos::View<int*> rank_offset( "rank_offset", mpi_size );
    Kokkos::parallel_scan( "compute_offset", mpi_size,
      KOKKOS_LAMBDA( int rank, int& offset, bool final )
    {
      if(final) rank_offset(rank) = offset;
      offset += send_count(rank);
    });

    auto send_count_host = Kokkos::create_mirror_view( send_count );
    // NOT mirror_VIEW : modified on device after
    auto rank_offset_send_host = Kokkos::create_mirror( rank_offset );
    Kokkos::deep_copy(rank_offset_send_host, rank_offset);
    Kokkos::deep_copy(send_count_host, send_count);

    Kokkos::View< real_t**, Kokkos::LayoutLeft > particles_send("particles_send", tracers.extent(1), tracers.extent(0));
    Kokkos::parallel_for( "Particle pack", nbParticles,
      KOKKOS_LAMBDA( uint32_t iParticle )
    {
      int rank = particle_domain(iParticle);
      int iParticle_new = Kokkos::atomic_fetch_add(&rank_offset(rank), 1);
      for( int ivar=0; ivar<particles_send.extent(1); ivar++ )
      {
        particles_send( ivar, iParticle_new ) = tracers( iParticle, ivar );
      }
    });

    std::vector<int> recv_count(mpi_size);
    MPI_Alltoall( send_count_host.data(), 1, MPI_INT,
                  recv_count.data()     , 1, MPI_INT,
                  MPI_COMM_WORLD);
    std::vector<int> rank_offset_recv(mpi_size);
    int offset = 0;
    for(int i=0; i<mpi_size; i++)
    {
      rank_offset_recv[i] = offset;
      offset+=recv_count[i];
    }
    int nbParticles_new = offset;
    Kokkos::View< real_t**, Kokkos::LayoutLeft > particles_recv("particles_recv", tracers.extent(1), nbParticles_new);
    MPI_Alltoallv( particles_send.data(), send_count_host.data(), rank_offset_send_host.data(), MPI_DOUBLE,
                   particles_recv.data(), recv_count.data()     , rank_offset_recv.data()     , MPI_DOUBLE,
                   MPI_COMM_WORLD);
    nbParticles = nbParticles_new;
    Kokkos::realloc( tracers, nbParticles, tracers.extent(1));

    Kokkos::parallel_for( "Particle unpack", nbParticles_new,
      KOKKOS_LAMBDA( uint32_t iParticle )
    {
      for( int ivar=0; ivar < particles_send.extent(1); ivar++ )
      {
        tracers( iParticle, ivar ) = particles_recv( ivar, iParticle );
      }
    });    

    Kokkos::parallel_for( "Particle update", nbParticles,
      KOKKOS_LAMBDA( uint32_t iParticle )
    {
      real_t& x = tracers(iParticle, PX);
      real_t& y = tracers(iParticle, PY);
      real_t& z = tracers(iParticle, PZ);
      real_t& vx = tracers(iParticle, VX);
      real_t& vy = tracers(iParticle, VY);
      real_t& vz = tracers(iParticle, VZ);

      real_t x01 = (x-xmin)/(xmax-xmin);
      real_t y01 = (y-ymin)/(ymax-ymin);
      real_t z01 = (z-zmin)/(zmax-zmin);
      assert( x01 >= 0 && x01 <= 1.0 );
      assert( y01 >= 0 && y01 <= 1.0 );
      assert( z01 >= 0 && x01 <= 1.0 );
      if( x01 == 0.0 ) x01 = nextafter(0.0, 1.0);
      if( x01 == 1.0 ) x01 = nextafter(1.0, 0.0);
      if( y01 == 0.0 ) y01 = nextafter(0.0, 1.0);
      if( y01 == 1.0 ) y01 = nextafter(1.0, 0.0);
      if( z01 == 0.0 ) z01 = nextafter(0.0, 1.0);
      if( z01 == 1.0 ) x01 = nextafter(1.0, 0.0);

      LightOctree::OctantIndex iOct = lmesh.getiOctFromPos( {x01,y01,z01} );
      assert(!iOct.isGhost);
      real_t oct_size = lmesh.getSize( iOct );
      LightOctree::pos_t oct_corner = lmesh.getCorner( iOct );
      oct_corner[IX] = xmin + oct_corner[IX] * (xmax-xmin);
      oct_corner[IY] = ymin + oct_corner[IY] * (ymax-ymin);
      oct_corner[IZ] = zmin + oct_corner[IZ] * (zmax-zmin);      
      LightOctree::pos_t cell_size; 
      cell_size[IX] = oct_size * (xmax-xmin)/bx;
      cell_size[IY] = oct_size * (ymax-ymin)/by;
      cell_size[IZ] = oct_size * (zmax-zmin)/bz;

      int ix = (x-oct_corner[IX])/cell_size[IX];
      int iy = (y-oct_corner[IY])/cell_size[IY];
      int iz = (z-oct_corner[IZ])/cell_size[IZ];      
      uint32_t iCell = ix + bx*iy + bx*by*iz;

      vx = U(iCell, fm[IU], iOct.iOct);
      vy = U(iCell, fm[IV], iOct.iOct);
      vz = U(iCell, fm[IW], iOct.iOct);
      x += dt * vx;
      y += dt * vy;
      z += dt * vz;
      x = xmin + fmod(x-2*xmin+xmax,xmax-xmin);
      y = ymin + fmod(y-2*ymin+xmax,ymax-ymin);
      z = zmin + fmod(z-2*zmin+xmax,zmax-zmin);
    });

    timers.get("Particles").stop();
  }

  // mesh adaptation (perform refine / coarsen)
  // at the end: most current data will be stored in U
  // amr cycle is automatically disabled when level_min == level_max
  if ( should_do_amr_cycle() ) {

    // before do_amr_cycle, up to date data are in U2
    // after  do_amr_cycle, up to date data are in U
    do_amr_cycle();

  } else {
    
    // just deep copy U2 into U 
    Kokkos::deep_copy(U,U2);

  }

  if ( should_do_load_balancing() ) {

    do_load_balancing();

  }

  // TODO
  // if ( should_write_restart_file() )
  //   write_restart_file();

} // SolverHydroMusclBlock::next_iteration_impl

// =======================================================
// =======================================================

// ///////////////////////////////////////////
// Wrapper to the actual computation routine
// ///////////////////////////////////////////
void SolverHydroMusclBlock::godunov_unsplit(real_t dt)
{
  
  godunov_unsplit_impl(U , U2, dt);

} // SolverHydroMusclBlock::godunov_unsplit

// =======================================================
// =======================================================
// ///////////////////////////////////////////
// Actual computation of Godunov scheme
// ///////////////////////////////////////////
void SolverHydroMusclBlock::godunov_unsplit_impl(DataArrayBlock data_in, 
                                                 DataArrayBlock data_out, 
                                                 real_t dt)
{

  // we need conservative variables in ghost cell to be up to date
  synchronize_ghost_data(UserDataCommType::UDATA);

  godunov_updater->update(data_in, Ughost, data_out, dt);

} // SolverHydroMusclBlock::godunov_unsplit_impl

// =======================================================
// =======================================================
void SolverHydroMusclBlock::save_solution_impl()
{

  timers.get("outputs").start();

  // TODO Add particle output
  this->io_manager->save_snapshot(U, Ughost, tracer_particles, m_iteration, m_t);

  timers.get("outputs").stop();
    
} // SolverHydroMusclBlock::save_solution_impl()

// =======================================================
// =======================================================
void SolverHydroMusclBlock::print_monitoring_info()
{

  int myRank = params.myRank;
  
  // only print on master
  if (myRank == 0) {
    timers.print();

    real_t t_tot   = timers.get("total").elapsed(Timers::Timer::Elapsed_mode_t::ELAPSED_CPU);

    printf("Perf             : %5.3f number of Mcell-updates/s\n",
           1.0 * m_total_num_cell_updates * (bx*by*bz) / t_tot * 1e-6);

    printf("Total number of cell-updates : %ld\n",
           m_total_num_cell_updates * (bx*by*bz));

  } // end myRank==0

} // SolverHydroMusclBlock::print_monitoring_info

// =======================================================
// =======================================================
void SolverHydroMusclBlock::synchronize_ghost_data(UserDataCommType t)
{

  timers.get("AMR: MPI ghosts").start();

#if BITPIT_ENABLE_MPI==1

  // select which data to exchange

  // 3 operations :
  // 1. resize ghost array
  // 2. create UserDataComm object
  // 3. perform MPI communications
  
  switch(t) {
  case UserDataCommType::UDATA: {
    GhostCommunicator comm(amr_mesh);
    comm.exchange_ghosts(U, Ughost);
  }
  default:
    break;
  } // end switch
  
#endif // BITPIT_ENABLE_MPI==1

  timers.get("AMR: MPI ghosts").stop();

} // SolverHydroMusclBlock::synchronize_ghost_data

// =======================================================
// =======================================================
void SolverHydroMusclBlock::mark_cells()
{

  // retrieve available / allowed names: fieldManager, and field map (fm)
  // necessary to access user data
  auto fm = fieldMgr.get_id2index();

  real_t error_min = configMap.getFloat("amr", "error_min", 0.2);
  real_t error_max = configMap.getFloat("amr", "error_max", 0.8);

  uint32_t nbfields = U.extent(1);

  // TEST HERE !
  DataArrayBlock Udata = U2;
  DataArrayBlock Ugroup("Ugroup", nbCellsPerOct_g, nbfields, nbOctsPerGroup);
  DataArrayBlock Qgroup("Qgroup", nbCellsPerOct_g, nbfields, nbOctsPerGroup);
  InterfaceFlags interface_flags(nbOctsPerGroup);

  // apply refinement criterion by parts
  
  uint32_t nbOcts = amr_mesh->getNumOctants();

  // number of group of octants, rounding to upper value
  uint32_t nbGroup = (nbOcts + nbOctsPerGroup - 1) / nbOctsPerGroup;

  MarkOctantsHydroFunctor::markers_t markers(nbOcts);

  for (uint32_t iGroup = 0; iGroup < nbGroup; ++iGroup) {

    timers.get("AMR: block copy").start();

    // Copy data from U to Ugroup
    CopyInnerBlockCellDataFunctor::apply(configMap, params, fm,
                                       blockSizes,
                                       ghostWidth,
                                       nbOcts,
                                       nbOctsPerGroup,
                                       U, Ugroup, 
                                       iGroup);
    CopyGhostBlockCellDataFunctor::apply(amr_mesh->getLightOctree(),
                                        configMap,
                                        params,
                                        fm,
                                        blockSizes,
                                        ghostWidth,
                                        nbOctsPerGroup,
                                        U,
                                        Ughost,
                                        Ugroup, 
                                        iGroup,
                                        interface_flags);

    timers.get("AMR: block copy").stop();

    timers.get("AMR: mark cells").start();

    // convert conservative variable into primitives ones for the given group
    ConvertToPrimitivesHydroFunctor::apply(configMap,
                                         params, 
                                         fm,
                                         blockSizes,
                                         ghostWidth,
                                         nbOcts,
                                         nbOctsPerGroup,
                                         iGroup,
                                         Ugroup, 
                                         Qgroup);

    // finaly apply refine criterion : 
    // call device functor to flag for refine/coarsen
    MarkOctantsHydroFunctor::apply(amr_mesh->getLightOctree(), configMap, params, fm,
                                   blockSizes, ghostWidth,
                                   nbOcts, nbOctsPerGroup,
                                   Qgroup, iGroup,
                                   error_min, error_max,
                                   markers);

    timers.get("AMR: mark cells").stop();

  } // end for iGroup


  MarkOctantsHydroFunctor::set_markers_pablo(markers, amr_mesh);

} // SolverHydroMusclBlock::mark_cells

// =======================================================
// =======================================================
void SolverHydroMusclBlock::adapt_mesh()
{

  timers.get("AMR: adapt").start();

  // 1. adapt mesh with mapper enabled
  amr_mesh->adapt(true);

  // Verify that adapt() doesn't need another iteration
  assert(amr_mesh->check21Balance());
  assert(!amr_mesh->checkToAdapt());

  // 2. re-compute connectivity
  amr_mesh->updateConnectivity();  
  
  timers.get("AMR: adapt").stop();

} // SolverHydroMusclBlock::adapt_mesh

// =======================================================
// =======================================================
void SolverHydroMusclBlock::load_balance_userdata()
{

  timers.get("AMR: load-balance").start();

  /* (Load)Balance the octree over the processes with communicating the data.
   * Preserve the family compact up to 3 levels over the max deep reached
   * in the octree. */
  {
    uint8_t levels = 3;

    amr_mesh->loadBalance_userdata(levels, U);

    // we probably need to resize arrays, ....
    Kokkos::realloc(U2,U.layout());
    Kokkos::realloc(Ughost, Ughost.extent(0), Ughost.extent(1), amr_mesh->getNumGhosts());

  }
  
  timers.get("AMR: load-balance").stop();

} // SolverHydroMusclBlock::load_balance_user_data

} // namespace muscl_block

} // namespace dyablo
