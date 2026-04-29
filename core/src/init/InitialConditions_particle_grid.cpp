#include "InitialConditions_base.h"
#include "AnalyticalFormula.h"

#include "foreach_cell/ForeachCell.h"
#include "particles/ForeachParticle.h"

#include "utils/units/Units.h"


namespace dyablo{

/**
 * Create particles along a cartesian grid, initial particle velocities are set using 
 * the rho_vx, rho_vy, rho_vz fields
 * Configured in .ini in the [particle_grid] section
 * - nx, ny, nz, the number of particles in each direction
 * - total_mass the cumulated mass of all the particles, each particle has the same mass
 * - dt_perturb : dt used to displace particles (using particle velocities)
 * 
**/
class InitialConditions_particle_grid : public InitialConditions{ 
    ForeachCell& foreach_cell;
    ForeachParticle foreach_particle;
    uint32_t nx, ny, nz;
    const real_t xmin, xmax;
    const real_t ymin, ymax;
    const real_t zmin, zmax;
    const uint32_t level_min;
    real_t total_mass;
    real_t dt_perturb;
    std::string particle_array_name;

public:
  InitialConditions_particle_grid(
        ConfigMap& configMap, 
        ForeachCell& foreach_cell,  
        Timers& timers )
  : foreach_cell(foreach_cell),
    foreach_particle( foreach_cell.get_amr_mesh(), configMap ),
    xmin( configMap.getValue<real_t>("mesh", "xmin", 0.0) ), xmax( configMap.getValue<real_t>("mesh", "xmax", 1.0) ),
    ymin( configMap.getValue<real_t>("mesh", "ymin", 0.0) ), ymax( configMap.getValue<real_t>("mesh", "ymax", 1.0) ),
    zmin( configMap.getValue<real_t>("mesh", "zmin", 0.0) ), zmax( configMap.getValue<real_t>("mesh", "zmax", 1.0) ),
    level_min(configMap.getValue<uint32_t>("amr", "level_min", 3)),
    particle_array_name(configMap.getValue<std::string>("particle_grid", "particle_array_name", "particles"))
  {    
    AMRmesh& pmesh = foreach_cell.get_amr_mesh();
    uint32_t default_nx = foreach_cell.blockSize()[IX]*pmesh.get_coarse_grid_size()[IX];
    uint32_t default_ny = foreach_cell.blockSize()[IY]*pmesh.get_coarse_grid_size()[IY];
    uint32_t default_nz = foreach_cell.blockSize()[IZ]*pmesh.get_coarse_grid_size()[IZ];
    this->nx = configMap.getValue<uint32_t>("particle_grid", "nx", default_nx);
    this->ny = configMap.getValue<uint32_t>("particle_grid", "ny", default_ny);
    this->nz = configMap.getValue<uint32_t>("particle_grid", "nz", default_nz);
    
    real_t default_total_mass=1.0, default_dt_perturb=0.0;
    bool cosmo = configMap.hasValue("cosmology", "astart");
    if( cosmo )
    {
      real_t astart = configMap.getValue<real_t>( "cosmology", "astart" );
      real_t omegam = configMap.getValue<real_t>( "cosmology", "omegam" );
      real_t omegab = configMap.getValue<real_t>( "cosmology", "omegab" );
      real_t omegav = configMap.getValue<real_t>( "cosmology", "omegav" );
      
      real_t omegak = 1.0 - omegam - omegav;
      real_t eta    = sqrt(omegam / astart + omegav * astart * astart + omegak);
      real_t dladt = astart * eta;

      real_t fomega;
      if (omegam >= 1.0 && omegav <= 0.0)
        fomega = 1.0;
      else
      {
        real_t dplus;
        {
          auto ddplus = [&](real_t a)
          {
            if (a <= 0.0)
              return 0.0;

            real_t eta = sqrt(omegam / a + omegav * a * a + 1.0 - omegam - omegav);
            return 2.5 / (eta * eta * eta);
          };

          // UGLY trapezoid rule integration
          const real_t Np = 1000;
          const real_t da = astart / Np;
          real_t sum      = 0.0;
          for (int i = 0; i < Np; ++i)
          {
            sum += 0.5 * (ddplus(i * da) + ddplus((i + 1) * da));
          }
          sum *= da;

          dplus = eta / astart * sum;
        }
        fomega = (2.5 / dplus - 1.5 * omegam / astart - omegak) / (eta * eta);
      }
      
      using Inv_Time = decltype( 1/Units::s() );
      real_t H0 = configMap.getValue_in_code_unit<Inv_Time>("cosmology", "H0");
      real_t four_pi_G = configMap.getValue<real_t>("gravity", "4_Pi_G", 4 * M_PI * Units::constant_to_code_units(Units::NEWTON_G()));

      real_t rhoc = 3.0 * H0 * H0 /( 2 * four_pi_G);
      real_t Vbox = (xmax-xmin) * (ymax-ymin) * (zmax -zmin);

      default_total_mass = ((omegam-omegab) * rhoc * Vbox);
      default_dt_perturb = 1/ (fomega * dladt )/ H0;
    }

    this->total_mass = configMap.getValue<real_t>("particle_grid", "total_mass", default_total_mass);
    this->dt_perturb = configMap.getValue<real_t>("particle_grid", "dt_perturb", default_dt_perturb);
  }

  void init( UserData& U )
  {
    int mpi_size = GlobalMpiSession::get_comm_world().MPI_Comm_size();
    int mpi_rank = GlobalMpiSession::get_comm_world().MPI_Comm_rank();

    uint32_t nx = this->nx;
    uint32_t ny = this->ny;
    uint32_t nz = this->nz;
    uint64_t nbpart_global = foreach_cell.getNumCells()*mpi_size;
    uint64_t ipart_global_begin = nbpart_global * mpi_rank / mpi_size;
    uint64_t ipart_global_end = nbpart_global * (mpi_rank + 1) / mpi_size;
    uint32_t nbpart_local = ipart_global_end - ipart_global_begin;

    U.new_ParticleArray(particle_array_name, nbpart_local);

    real_t Lx = this->xmax-this->xmin;
    real_t Ly = this->ymax-this->ymin;
    real_t Lz = this->zmax-this->zmin;
    real_t xmin = this->xmin;
    real_t ymin = this->ymin;
    real_t zmin = this->zmin;

    UserData::ParticleArray_t P = U.getParticleArray( particle_array_name );

    //printf("%d %lu %lu %lu %d %d\n", mpi_rank, nbpart_global, ipart_global_begin, ipart_global_end, nbpart_local, P.getNumParticles()));

    // Local counter for each MPI process
    Kokkos::View<uint64_t> count("count");
    Kokkos::deep_copy(count, 0); // initialize count to 0

    ForeachCell::CellMetaData cellmetadata = foreach_cell.getCellMetaData();

    foreach_cell.foreach_cell("InitialConditions_grafic_zoom::fill", U.getShape(),
      KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell) {

        auto pos = cellmetadata.getCellCenter(iCell);
        uint64_t current_local_count = Kokkos::atomic_fetch_add(&count(), 1);
        uint64_t ipart_global = current_local_count + ipart_global_begin;  

        // Only particles in the MPI range are stored
        if (ipart_global < ipart_global_end) {

          // iPart values are shared between mpi processes
          uint32_t iPart = ipart_global - ipart_global_begin;

          P.pos(iPart, IX) = pos[IX];
          P.pos(iPart, IY) = pos[IY];
          P.pos(iPart, IZ) = pos[IZ];   
        }
    });

    U.distributeParticles(particle_array_name);

    real_t mass = this->total_mass / (nx*ny*nz); // mass of a coarse level particle
    real_t dt_perturb = this->dt_perturb;
    uint32_t level_min = this->level_min;
    printf("Init particles : nb particles=%lu, total_mass=%e, coarse mass=%e\n", nbpart_global, this->total_mass, mass);

    // Create particle attributes
    U.new_ParticleAttribute(particle_array_name, "vx");
    U.new_ParticleAttribute(particle_array_name, "vy");
    U.new_ParticleAttribute(particle_array_name, "vz");
    U.new_ParticleAttribute(particle_array_name, "mass");
    U.new_ParticleAttribute(particle_array_name, "birth_time");

    enum VarIndex_particle_grid { IVX, IVY, IVZ, IMASS, IBIRTH, IRHO};
      
    {
      UserData::ParticleArray_t P = U.getParticleArray( particle_array_name );
      auto Pout = U.getParticleAccessor( particle_array_name,
                                        { {"vx", IVX}, 
                                          {"vy", IVY},
                                          {"vz", IVZ},
                                          {"mass", IMASS}, {"birth_time", IBIRTH} });
      auto Uin = U.getAccessor( { {"rho", IRHO},
                                  {"rho_vx", IVX}, 
                                  {"rho_vy", IVY},
                                  {"rho_vz", IVZ} });

      ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

      foreach_particle.foreach_particle("InitialConditions_particle_grid::init_attributes", P,
      KOKKOS_LAMBDA (ParticleData::ParticleIndex iPart) 
      {
        ForeachCell::CellMetaData::pos_t pos = {P.pos(iPart, IX), P.pos(iPart, IY), P.pos(iPart, IZ)};
        ForeachCell::CellIndex iCell = cells.getCellFromPos( pos );
        int level = cells.getLevel(iCell);

        Pout.at( iPart, IMASS ) = mass/pow(2, 3*(level-level_min)); // mass is divided by 8 at each level of refinement
        Pout.at( iPart, IBIRTH ) = 1000.0;

        real_t rho = Uin.at(iCell, IRHO);
        real_t u = Uin.at(iCell, IVX) / rho;
        real_t v = Uin.at(iCell, IVY) / rho;
        real_t w = Uin.at(iCell, IVZ) / rho;

        Pout.at( iPart, IVX ) = u;
        Pout.at( iPart, IVY ) = v;
        Pout.at( iPart, IVZ ) = w;

        P.pos( iPart, IX ) = P.pos( iPart, IX ) + u * dt_perturb;
        P.pos( iPart, IY ) = P.pos( iPart, IY ) + v * dt_perturb;
        P.pos( iPart, IZ ) = P.pos( iPart, IZ ) + w * dt_perturb;

        // Compute periodic position
        P.pos(iPart, IX) = fmod( (P.pos(iPart, IX) - xmin) + (Lx) , Lx) + xmin;
        P.pos(iPart, IY) = fmod( (P.pos(iPart, IY) - ymin) + (Ly) , Ly) + ymin;
        P.pos(iPart, IZ) = fmod( (P.pos(iPart, IZ) - zmin) + (Lz) , Lz) + zmin;

      });
    }

    U.distributeParticles(particle_array_name);
  }  
}; 

} // namespace dyablo


FACTORY_REGISTER(dyablo::InitialConditionsFactory, 
                 dyablo::InitialConditions_particle_grid, 
                 "particle_grid");

