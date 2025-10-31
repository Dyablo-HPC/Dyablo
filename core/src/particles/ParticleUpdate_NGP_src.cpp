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
    timers(timers)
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
      
      real_t aexp = Pdata.at( iPart, IBirth);
      real_t mass = Pdata.at( iPart, IMass);
      real_t src_contrib = (aexp > 0 ? mass : 0.0)/ (size[IX]*size[IY]*size[IZ]); ;  
      Kokkos::atomic_add( &Uin.at( iCell, ISrc ), src_contrib ) ;
    });   
    
    timers.get("ParticleUpdate_NGP_src").stop();
  }

private:
  ForeachCell& foreach_cell;
  ForeachParticle foreach_particle;
  Timers& timers;  
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::ParticleUpdateFactory, 
                  dyablo::ParticleUpdate_NGP_src, 
                  "ParticleUpdate_NGP_src")

