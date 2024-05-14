#include "Compute_dt_base.h"

#include "utils_hydro.h"

#include "states/State_forward.h"

namespace dyablo {


class Compute_dt_rad : public Compute_dt
{
public:
  Compute_dt_rad(   ConfigMap& configMap,
                        ForeachCell& foreach_cell,
                        Timers& timers )
  : foreach_cell(foreach_cell),
    gamma0( configMap.getValue<real_t>("hydro","gamma0", 1.4) )
  {
    real_t default_cfl = 0.5;
    if (configMap.hasValue("hydro", "cfl")) {
      std::cout << "WARNING : hydro/cfl is deprecated in .ini, use dt/hydro_cfl instead !" << std::endl;
      default_cfl = configMap.getValue<real_t>("hydro", "cfl");
    }
    this->cfl = configMap.getValue<real_t>("dt", "hydro_cfl", default_cfl);
  }

  void compute_dt( const UserData& U, ScalarSimulationData& scalar_data )
  {

    this->ctilde = scalar_data.get<real_t>("ctilde"); // we use the clight modified at each time step
    real_t dt_local;

    dt_local = compute_dt_aux<RadState>(U);

    DYABLO_ASSERT_HOST_RELEASE(dt_local>0, "invalid dt = " << dt_local);

    real_t dt;
    auto communicator = foreach_cell.get_amr_mesh().getMpiComm();
    communicator.MPI_Allreduce(&dt_local, &dt, 1, MpiComm::MPI_Op_t::MIN);

    scalar_data.set<real_t>("dt", dt);
  }

  template< typename State >
  double compute_dt_aux( const UserData& U )
  {
    using PrimState = typename State::PrimState;
    using ConsState = typename State::ConsState;

    int ndim = foreach_cell.getDim();
    real_t gamma0 = this->gamma0;
    real_t ctilde = this->ctilde;

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

    std::vector< UserData::FieldAccessor::FieldInfo> fields_info = ConsState::getFieldsInfo();

    UserData::FieldAccessor Uin = U.getAccessor( ConsState::getFieldsInfo() );

    real_t inv_dt;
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

      real_t vx = cs + FABS(qLoc.u);
      real_t vy = cs + FABS(qLoc.v);
      real_t vz = (ndim==2)? 0 : cs + FABS(qLoc.w);

	    inv_dt_update = FMAX( inv_dt_update, ctilde/dx+ ctilde/dy + ctilde/dz );
      
    }, Kokkos::Max<real_t>(inv_dt) );

    real_t dt = cfl / inv_dt;
    DYABLO_ASSERT_HOST_RELEASE(dt>0, "invalid dt = " << dt);
    return dt;
  }

private:
  ForeachCell& foreach_cell;

  real_t cfl;
  real_t gamma0;
  real_t ctilde;
};


} // namespace dyablo 

FACTORY_REGISTER( dyablo::Compute_dtFactory, dyablo::Compute_dt_rad, "Compute_dt_rad" );
