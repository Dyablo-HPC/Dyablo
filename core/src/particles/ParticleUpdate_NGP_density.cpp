#include "ParticleUpdate_base.h"

#include "ForeachParticle.h"

namespace dyablo {

class ParticleUpdate_PIC_density : public ParticleUpdate {
public:
  ParticleUpdate_PIC_density(
          ConfigMap& configMap,
          ForeachCell& foreach_cell,
          Timers& timers) 
  : foreach_cell(foreach_cell),
    foreach_particle(foreach_cell.get_amr_mesh(), configMap),
    timers(timers)
  {}

  ~ParticleUpdate_PIC_density() {}

  void update( UserData& U, real_t dt) 
  {
    timers.get("ParticleUpdate_PIC_density").start();

    enum VarIndex_g{
      IRho, IRhoG
    };
    enum VarIndex_particle{
      IMass
    };

    auto Uin = U.getAccessor( {{"rho", IRho}, {"rho_g", IRhoG}} );
    const ForeachParticle::ParticleArray& Ppos = U.getParticleArray( "particles" );
    UserData::ParticleAccessor Pdata = U.getParticleAccessor( "particles", {{"mass", IMass}} );

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

    foreach_particle.foreach_particle( "particles_update_position", Ppos,
      KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart )
    {
      ForeachCell::CellIndex iCell = cells.getCellFromPos( {Ppos.pos(iPart, IX), Ppos.pos(iPart, IY), Ppos.pos(iPart, IZ)} );
      auto size = cells.getCellSize( iCell );
      real_t rho_contrib = Pdata.at( iPart, IMass ) / (size[IX]*size[IY]*size[IZ]);

      Kokkos::atomic_add( &Uin.at( iCell, IRhoG ), rho_contrib ) ;
    });   

    timers.get("ParticleUpdate_PIC_density").stop();
  }

private:
  ForeachCell& foreach_cell;
  ForeachParticle foreach_particle;
  Timers& timers;  
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::ParticleUpdateFactory, 
                  dyablo::ParticleUpdate_PIC_density, 
                  "ParticleUpdate_PIC_density")
