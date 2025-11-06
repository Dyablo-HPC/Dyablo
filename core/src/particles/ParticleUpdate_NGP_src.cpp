#include "ParticleUpdate_base.h"

#include "ForeachParticle.h"

namespace dyablo {

class ParticleUpdate_NGP_src : public ParticleUpdate {
public:
    using pos_t = Kokkos::Array<real_t, 3>;

  ParticleUpdate_NGP_src(
          ConfigMap& configMap,
          ForeachCell& foreach_cell,
          Timers& timers) 
  : foreach_cell(foreach_cell),
    foreach_particle(foreach_cell.get_amr_mesh(), configMap),
    timers(timers),
    t_life_star(configMap.getValue_in_code_unit<Units::Time>("rad", "t_life_star", "10 Myr")),
    cosmology(configMap.getValue<bool>("cosmology", "active", false))
    {}

  ~ParticleUpdate_NGP_src() {}

  void update( UserData& U, ScalarSimulationData& scalar_data) 
  {
    timers.get("ParticleUpdate_NGP_src").start();

    enum VarIndex{
      ISrc
    };
    enum VarIndex_particle{
      IMass, IBirth
    };

    real_t aexp = scalar_data.get<real_t>("aexp");
    const real_t time = cosmology ? scalar_data.get<real_t>("time_physical") : scalar_data.get<real_t>("time");
    const real_t dt = scalar_data.get<real_t>("dt");
    const real_t dt_physical = Units::supercomoving_to_physical<Units::Time>(dt, aexp);

    real_t t_life_star = this->t_life_star;

    auto Uin = U.getAccessor( {{"src", ISrc}} );
    const ForeachParticle::ParticleArray& Ppos = U.getParticleArray( "particles" );
    UserData::ParticleAccessor Pdata = U.getParticleAccessor( "particles", {{"mass", IMass}, {"birth_time", IBirth}} );

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

    foreach_cell.foreach_cell( "ParticleUpdate_NGP_src::clean_src", Uin.getShape(),
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      Uin.at(iCell, ISrc) = 0.0;
    });

    foreach_particle.foreach_particle( "ParticleUpdate_NGP_src::projection", Ppos,
      KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart )
    {
       pos_t part_pos = {Ppos.pos(iPart, IX), Ppos.pos(iPart, IY), Ppos.pos(iPart, IZ)};

      ForeachCell::CellIndex iCell = cells.getCellFromPos( part_pos );
      auto size = cells.getCellSize( iCell );
      
      real_t birth_time = Pdata.at( iPart, IBirth); // Negative birth_time corresponds to a star
      real_t mass = Pdata.at( iPart, IMass);

      // Age of the star
      real_t age_physical = fabs(time - birth_time);

      // Add mass contribution for a star
      real_t src_contrib = 0.0;
      if( birth_time < 0 && age_physical < t_life_star)
        src_contrib =  mass / (size[IX]*size[IY]*size[IZ]);      

    //if(mass>0 && birth_time <0)
    //  printf("Particle src: mass=%e birth_time=%e age=%e t_life=%e agedelta=%e\n", mass, birth_time, age_physical, t_life_star, (age_physical + dt_physical));

      Kokkos::atomic_add( &Uin.at( iCell, ISrc ), src_contrib ) ;
    });   
    
    timers.get("ParticleUpdate_NGP_src").stop();
  }

private:
  ForeachCell& foreach_cell;
  ForeachParticle foreach_particle;
  Timers& timers;  

  real_t t_life_star;
  bool cosmology;
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::ParticleUpdateFactory, 
                  dyablo::ParticleUpdate_NGP_src, 
                  "ParticleUpdate_NGP_src")

