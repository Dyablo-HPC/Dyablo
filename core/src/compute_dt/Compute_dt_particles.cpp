#include "Compute_dt_base.h"

#include "utils_hydro.h"

#include "states/State_forward.h"

namespace dyablo {


class Compute_dt_particles : public Compute_dt
{
public:
  Compute_dt_particles(   ConfigMap& configMap,
                        ForeachCell& foreach_cell,
                        Timers& timers )
  : foreach_cell(foreach_cell),
    foreach_particle(foreach_cell.get_amr_mesh(), configMap),
    cfl( configMap.getValue<real_t>("hydro", "cfl", 0.5) ),
    gamma0( configMap.getValue<real_t>("hydro","gamma0", 1.4) ),
    smallr( configMap.getValue<real_t>("hydro","smallr", 1e-10) ),
    smallc( configMap.getValue<real_t>("hydro","smallc", 1e-10) ),
    has_mhd( configMap.getValue<std::string>("hydro", "update", "HydroUpdate_hancock").find("MHD") != std::string::npos )
  {}

  double compute_dt( const UserData& U )
  {
    if( has_mhd )
      return compute_dt_aux<MHDState>(U);
    else
      return compute_dt_aux<HydroState>(U);
  }

  template< typename State >
  double compute_dt_aux( const UserData& U )
  {
    using PrimState = typename State::PrimState;
    using ConsState = typename State::ConsState;
    using pos_t = Kokkos::Array<real_t, 3>;

    enum VarIndex_particle{
      IVX,IVY,IVZ
    };

    int ndim = foreach_cell.getDim();
    real_t gamma0 = this->gamma0;

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

    std::vector< UserData::FieldAccessor::FieldInfo> fields_info = ConsState::getFieldsInfo();

    UserData::FieldAccessor Uin = U.getAccessor( ConsState::getFieldsInfo() );


    real_t inv_dt2;
    foreach_cell.reduce_cell( "compute_dt", U.getShape(),
    KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell, real_t& inv_dt_update )
    {
      auto cell_size = cells.getCellSize(iCell);
      real_t dx = cell_size[IX];
      real_t dy = cell_size[IY];
      real_t dz = cell_size[IZ];
      
      ConsState uLoc;
      if (ndim == 2)
        getConservativeState<2>(Uin, iCell, uLoc);
      else
        getConservativeState<3>(Uin, iCell, uLoc);
      
      PrimState qLoc = consToPrim<3>(uLoc, gamma0);
      const real_t cs = sqrt(qLoc.p * gamma0 / qLoc.rho);

      real_t vx = cs + sqrt(qLoc.u*qLoc.u);
      real_t vy = cs + sqrt(qLoc.v*qLoc.v);
      real_t vz = (ndim==2)? 0 : cs + sqrt(qLoc.w*qLoc.w);

      inv_dt_update = FMAX( inv_dt_update, vx/dx);
      inv_dt_update = FMAX( inv_dt_update, vy/dy);
      inv_dt_update = FMAX( inv_dt_update, vz/dz);

    }, Kokkos::Max<real_t>(inv_dt2) );

    
    real_t inv_dt;
    const ForeachParticle::ParticleArray& Ppos = U.getParticleArray( "particles" );
    UserData::ParticleAccessor Pdata = U.getParticleAccessor( "particles", {{"vx", IVX},{"vy", IVY},{"vz", IVZ}} );

    constexpr real_t small_v = 1.0e-10;
    foreach_particle.reduce_particle( "compute_dt", Ppos,
    KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart, real_t& inv_dt_update )
    {
      pos_t part_pos = {Ppos.pos(iPart, IX), Ppos.pos(iPart, IY), Ppos.pos(iPart, IZ)};
      ForeachCell::CellIndex iCell = cells.getCellFromPos( part_pos );

      pos_t cell_size = cells.getCellSize( iCell );
      
      real_t dx = cell_size[IX];
      real_t dy = cell_size[IY];
      real_t dz = cell_size[IZ];

      real_t vx = small_v + Pdata.at( iPart, IVX );
      real_t vy = small_v + Pdata.at( iPart, IVY );
      real_t vz = small_v + Pdata.at( iPart, IVZ );
      real_t v= sqrt(vx*vx+vy*vy+vz*vz);
      real_t dmin=FMIN(FMIN(dx,dy),dz);
      inv_dt_update = FMAX( inv_dt_update, v/dmin);

    }, Kokkos::Max<real_t>(inv_dt) );

    real_t dt = cfl / FMAX(inv_dt,inv_dt2);
    assert(dt>0);
    return dt;
  }

private:
  ForeachCell& foreach_cell;
  ForeachParticle foreach_particle;

  real_t cfl;
  real_t gamma0, smallr, smallc;  
  bool has_mhd;
};


} // namespace dyablo 

FACTORY_REGISTER( dyablo::Compute_dtFactory, dyablo::Compute_dt_particles, "Compute_dt_particles" );
