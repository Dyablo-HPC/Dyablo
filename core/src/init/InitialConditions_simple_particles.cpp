#include "InitialConditions_base.h"
#include "AnalyticalFormula.h"

#include "foreach_cell/ForeachCell.h"
#include "particles/ForeachParticle.h"

#include "states/State_forward.h"

namespace dyablo{

class InitialConditions_simple_particles : public InitialConditions{ 
    ForeachCell& foreach_cell;
    ForeachParticle foreach_particle;
    real_t gamma0;
    int npart;
    Kokkos::View<double*> px,py,pz,vx,vy,vz,mass;
public:
  InitialConditions_simple_particles(
        ConfigMap& configMap, 
        ForeachCell& foreach_cell,  
        Timers& timers )
  : foreach_cell(foreach_cell),
    foreach_particle( foreach_cell.get_amr_mesh(), configMap ),
    gamma0(configMap.getValue<real_t>("hydro", "gamma0", 1.4)),
    npart(configMap.getValue<int>("simple_particles", "npart", 1)),
    px( "px", npart ), py( "py", npart ), pz( "pz", npart ), 
    vx( "vx", npart ), vy( "vy", npart ), vz( "vz", npart ), 
    mass( "mass", npart )
  {    
    auto parse_array = [&](const Kokkos::View<double*>& a, const std::string& var)
    {
      std::string lst = configMap.getValue<std::string>("simple_particles", var, "");
      if(lst.size() == 0) return; // default set to 0

      auto ah = Kokkos::create_mirror_view(a);

      std::istringstream sstream(lst+",");
      for( int i=0; i<npart; i++ )
      {
        real_t v;
        sstream >> v;
        char sep;
        sstream >> sep;
        if( sstream.fail() || sep!=',' )
        {
          std::cout << "input error for simple_particles/" << var << "='" << lst << "'" << std::endl;
          std::cout << "parsed " << i << "/" << npart << " values : " << std::endl;
          for( int k=0; k<i; k++ )
            std::cout << ah(k) << " ";
          std::cout << std::endl;
          break;
        }

        ah(i) = v;
      }
      
      Kokkos::deep_copy(a, ah);
    };

    parse_array(px, "px");
    parse_array(py, "py");
    parse_array(pz, "pz");
    parse_array(vx, "vx");
    parse_array(vy, "vy");
    parse_array(vz, "vz");
    parse_array(mass, "mass");

  }

  void init( UserData& U )
  {
    AMRmesh& pmesh     = foreach_cell.get_amr_mesh();
    real_t gamma0 = this->gamma0;
    int ndim = pmesh.getDim();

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

        foreach_cell.foreach_cell( "InitialConditions_simple_particles::fill_U", U.getShape(),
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
      U.new_ParticleArray("particles", npart);
      U.new_ParticleAttribute("particles", "vx");
      U.new_ParticleAttribute("particles", "vy");
      U.new_ParticleAttribute("particles", "vz");
      U.new_ParticleAttribute("particles", "mass");

      const ForeachParticle::ParticleArray& P = U.getParticleArray("particles"); 

      enum VarIndex_particle{
        IVX, IVY, IVZ, IM
      };

      const UserData::ParticleAccessor Pdata = U.getParticleAccessor("particles", 
                                              {{"vx", IVX}, 
                                               {"vy", IVY},
                                               {"vz", IVZ},
                                               {"mass", IM}});

      const Kokkos::View<double*>& px = this->px;
      const Kokkos::View<double*>& py = this->py;
      const Kokkos::View<double*>& pz = this->pz;
      const Kokkos::View<double*>& vx = this->vx;
      const Kokkos::View<double*>& vy = this->vy;
      const Kokkos::View<double*>& vz = this->vz;
      const Kokkos::View<double*>& mass = this->mass;

      foreach_particle.foreach_particle("InitialConditions_simple_particles", P,
        KOKKOS_LAMBDA (ParticleData::ParticleIndex iPart) {      
          P.pos(iPart, IX) = px(iPart);
          P.pos(iPart, IY) = py(iPart);
          P.pos(iPart, IZ) = pz(iPart);

          Pdata.at(iPart, IVX) = vx(iPart);
          Pdata.at(iPart, IVY) = vy(iPart);
          Pdata.at(iPart, IVZ) = vz(iPart);
          Pdata.at(iPart, IM)  = mass(iPart);
        });

    }

    U.distributeParticles("particles");
  }  
}; 

} // namespace dyablo


FACTORY_REGISTER(dyablo::InitialConditionsFactory, 
                 dyablo::InitialConditions_simple_particles, 
                 "simple_particles");

