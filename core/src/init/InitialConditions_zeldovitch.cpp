#include "InitialConditions_base.h"
#include "AnalyticalFormula.h"

#include "foreach_cell/ForeachCell.h"
#include "particles/ForeachParticle.h"

#include "states/State_forward.h"

namespace dyablo{

class InitialConditions_Zeldovitch : public InitialConditions{ 
    struct Data{
        ForeachCell& foreach_cell;
        ForeachParticle foreach_particle;
    } data;

    int ndim;
    real_t ymin, ymax, zmin, zmax;
    int np_along_dir;
    real_t H0, omegam, a_start, a_cross, LBox, gamma0;

public:
  InitialConditions_Zeldovitch(
        ConfigMap& configMap, 
        ForeachCell& foreach_cell,  
        Timers& timers )
  : data({
      foreach_cell,
      ForeachParticle(foreach_cell.get_amr_mesh(), configMap)
    }),
    ndim(configMap.getValue<int>("mesh", "ndim", 3)),
    ymin(configMap.getValue<real_t>("mesh", "ymin", 0.0)),
    ymax(configMap.getValue<real_t>("mesh", "ymax", 1.0)),
    zmin(configMap.getValue<real_t>("mesh", "zmin", 0.0)),
    zmax(configMap.getValue<real_t>("mesh", "zmax", 1.0)),
    np_along_dir(configMap.getValue<int>("zeldovitch", "n_part_along_dir", 64)),
    H0(configMap.getValue<real_t>("cosmology", "H0", 67.0)),
    omegam(configMap.getValue<real_t>("cosmology", "omega_m", 0.3)),
    a_start(configMap.getValue<real_t>("cosmology", "aStart", 0.01)),
    a_cross(configMap.getValue<real_t>("zeldovitch", "aCross")),
    LBox(configMap.getValue<real_t>("zeldovitch", "Lbox", 400.0)),
    gamma0(configMap.getValue<real_t>("hydro", "gamma0", 1.4))
  {
    if (ndim == 2)
        throw std::runtime_error("Error ! Zeldovitch pancake test should only be run in 3D");

  }

  void init( UserData& U )
  {
    ForeachCell& foreach_cell = data.foreach_cell;
    ForeachParticle& foreach_particle = data.foreach_particle;
    AMRmesh& pmesh     = foreach_cell.get_amr_mesh();

    uint32_t ndim = pmesh.getDim();
    real_t gamma0 = this->gamma0;

    // Reallocate and fill U
    {
        using State_t = ConsHydroState;

        std::set<std::string> fields;
        {
            for( const auto& field_info : State_t::getFieldsInfo() )
                fields.insert( field_info.name );
        }
        U.new_fields( fields );

        ForeachCell::CellMetaData cellmetadata = foreach_cell.getCellMetaData();

        const UserData::FieldAccessor Uout = U.getAccessor( State_t::getFieldsInfo() );

        foreach_cell.foreach_cell( "InitialConditions_Zeldovitch::fill_U", U.getShape(),
                    KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell_U )
        {
            State_t val{};
            val.rho   = 1.0;
            val.e_tot = 1.0 / (gamma0-1.0);
            val.rho_u = 0.0;
            val.rho_v = 0.0;
            val.rho_w = 0.0;

            if (ndim == 2)
                setConservativeState<2>(Uout, iCell_U, val);
            else
                setConservativeState<3>(Uout, iCell_U, val);
        });
    }

    // Setting up particles

    int rank = GlobalMpiSession::get_comm_world().MPI_Comm_rank();

    if (rank == 0) {    
      int total_nparts = np_along_dir*np_along_dir*np_along_dir;
      U.new_ParticleArray("particles", total_nparts);
      U.new_ParticleAttribute("particles", "vx");
      U.new_ParticleAttribute("particles", "vy");
      U.new_ParticleAttribute("particles", "vz");
      U.new_ParticleAttribute("particles", "qx");
      U.new_ParticleAttribute("particles", "qy");
      U.new_ParticleAttribute("particles", "qz");
      U.new_ParticleAttribute("particles", "mass");

      const ForeachParticle::ParticleArray& P = U.getParticleArray("particles"); 

      enum VarIndex_particle{
        IVX, IVY, IVZ, IQX, IQY, IQZ, IM
      };

      const UserData::ParticleAccessor Pdata = U.getParticleAccessor("particles", 
                                              {{"vx", IVX}, 
                                               {"vy", IVY},
                                               {"vz", IVZ},
                                               {"qx", IQX},
                                               {"qy", IQY},
                                               {"qz", IQZ},
                                               {"mass", IM}});

      int Nx = np_along_dir;
      int Ny = Nx;
      int Nz = Nx;

      int NxNy = Nx*Ny;

      const real_t omegam = this->omegam;
      const real_t omegav = 1.0 - omegam;

      const real_t H0 = this->H0;
      const real_t LBoxMpc = LBox/H0;

      const real_t dx = LBoxMpc / Nx;
      const real_t dy = 1.0 / Ny;
      const real_t dz = 1.0 / Nz;
      const real_t k = 2.0*M_PI / Nx;

      const real_t a_cross = this->a_cross;
      const real_t a_start = this->a_start;

      const real_t rstar = LBoxMpc;
      const real_t tstar = 2.0 / H0 / sqrt(omegam);
      const real_t vstar = rstar / tstar;
      const real_t vel_norm = a_start / vstar;

      foreach_particle.foreach_particle("InitialConditions_Zeldovitch::set_pos", P,
        KOKKOS_LAMBDA (ParticleData::ParticleIndex iPart) {

          auto ddplus = [&](real_t a) {
            if (a <= 0.0)
              return 0.0;

            real_t eta = sqrt(omegam/a + omegav*a*a+1.0-omegam-omegav);
            return 2.5 / (eta*eta*eta);
          };

          auto dplus = [&](real_t a, real_t omegam, real_t omegav) {
            real_t eta = sqrt(omegam/a+omegav*a*a+1.0-omegam-omegav);

            // UGLY trapezoid rule integration
            const real_t Np = 1000;
            const real_t da = a/Np;
            real_t sum = 0.0;
            for (int i=0; i < Np; ++i) {
              sum += 0.5 * (ddplus(i*da) + ddplus((i+1)*da));
            }

            sum *= da;

            return eta/a*sum;
          };

          auto dladt = [&](real_t a, real_t omegam, real_t omegav) {
            real_t eta = sqrt(omegam/a+omegav*a*a+1.0-omegam-omegav);
            return a*eta;
          };

          auto fomega = [&](real_t a, real_t omegam, real_t omegav) {
            if (omegam >= 1.0 && omegav <= 0.0)
              return 1.0;

            real_t omegak = 1.0-omegam-omegav;
            real_t eta = sqrt(omegam/a+omegav*a*a+omegak);
            return (2.5/dplus(a, omegam, omegav) - 1.5*omegam/a-omegak)/(eta*eta);
          };

          real_t A = 1.0/(dplus(a_cross, omegam, omegav)*k);

          real_t Dp = dplus(a_start, omegam, omegav);
          real_t vfact = fomega(a_start, omegam, omegav)*H0*dladt(a_start, omegam, omegav)/a_start;

          int iix = iPart % Nx;
          int iiy = (iPart / Nx) % Nz;
          int iiz = (iPart / NxNy);

          const real_t pert = A*Dp*sin(k*(iix+0.5));
      
          /* Basic ICs */
          P.pos(iPart, IX) = (iix + 0.5 + pert) * dx / LBoxMpc;
          P.pos(iPart, IY) = dy * (iiy+0.5);
          P.pos(iPart, IZ) = dz * (iiz+0.5);

          Pdata.at(iPart, IQX) = iix;
          Pdata.at(iPart, IQY) = iiy;
          Pdata.at(iPart, IQZ) = iiz;

          Pdata.at(iPart, IVX) = pert*dx*vfact * vel_norm;
          Pdata.at(iPart, IVY) = 0.0;
          Pdata.at(iPart, IVZ) = 0.0;
          Pdata.at(iPart, IM)  = 1.0 / total_nparts;

          //   std::cout <<  P.pos(iPart, IX) << " " <<  P.pos(iPart, IY) << " "
         //    <<  P.pos(iPart, IZ) << " " << iiz << " " << iPart << " " <<
         //   Nx << " " << Ny << " " <<  Nz << " " << Pdata.at(iPart, IVX) << " " <<  Pdata.at(iPart, IVY) << " "<<  Pdata.at(iPart, IVZ) 
         //    << " " <<Pdata.at(iPart, IM)<<  std::endl;

        });

    }

    U.distributeParticles("particles");
  }  
}; 

} // namespace dyablo


FACTORY_REGISTER(dyablo::InitialConditionsFactory, 
                 dyablo::InitialConditions_Zeldovitch, 
                 "zeldovitch");

