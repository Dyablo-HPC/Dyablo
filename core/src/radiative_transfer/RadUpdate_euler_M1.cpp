#include "radiative_transfer/RadUpdate_base.h"
#include "radiative_transfer/RadUpdate_utils.h"
#include "utils/units/Units.h"

namespace dyablo {
namespace{

using GhostedArray = ForeachCell::CellArray_global_ghosted;
using GlobalArray = ForeachCell::CellArray_global;
using PatchArray = ForeachCell::CellArray_patch;
using CellIndex = ForeachCell::CellIndex;
using FieldArray = UserData::FieldAccessor;

enum VarIndex_rad {IDR, IUR, IVR, IWR, IXE};


}// namespace
}// namespace dyablo

#include "hydro/CopyGhostBlockCellData.h"

namespace dyablo {

/**
 * @brief Euler update algorithm
 * 
 * @tparam State the type of state to treat
 */
template<typename State_>
class RadUpdate_euler_M1 : public RadUpdate {
public:
  using State     = State_;
  using PrimState = typename State::PrimState;
  using ConsState = typename State::ConsState;

  RadUpdate_euler_M1(
          ConfigMap& configMap,
          ForeachCell& foreach_cell,
          Timers& timers) 
  : foreach_cell(foreach_cell),
    timers(timers),
    params(configMap),
    bc_manager(configMap)
  {
  }

  ~RadUpdate_euler_M1() {}

  /**
   * @brief Solves hydro for one step using the euler method
   * 
   * @param Uin the input global array
   * @param Uout the output global array
   * @param dt the timestep
   */
  void update( UserData& U, ScalarSimulationData& scalar_data) 
  {
    uint32_t ndim = foreach_cell.getDim();
    if (ndim == 2)
      update_aux<2>(U, scalar_data);
    else if (ndim == 3)
      update_aux<3>(U, scalar_data);  
    else
      DYABLO_ASSERT_HOST_RELEASE(false, "invalid ndim = " << ndim);
  }

  template< int ndim >
  void update_aux( UserData& U, ScalarSimulationData& scalar_data) 
  {
    
    real_t dt = scalar_data.get<real_t>("dt");
    real_t ctilde = scalar_data.get<real_t>("ctilde");  // we use the ctilde at each time step

    this->params.ctilde = ctilde;

    const RiemannParams& params = this->params; 

    auto bc_manager = this->bc_manager;

    Timers& timers = this->timers; 

    ForeachCell& foreach_cell = this->foreach_cell;

    //auto Uin = U.getAccessor( {{"e_rad", VarIndex_rad::IDR}, {"fx_rad", VarIndex_rad::IUR}, {"fy_rad", VarIndex_rad::IVR}, {"fz_rad", VarIndex_rad::IWR}, {"xe", VarIndex_rad::IXE}} );
    //auto Uout = U.getAccessor( {{"e_rad_next", VarIndex_rad::IDR}, {"fx_rad_next", VarIndex_rad::IUR}, {"fy_rad_next", VarIndex_rad::IVR}, {"fz_rad_next", VarIndex_rad::IWR}, {"xe_next", VarIndex_rad::IXE}} );

    auto fields_info = ConsState::getFieldsInfo();
    UserData::FieldAccessor Uin = U.getAccessor( fields_info );
    auto fields_info_next = fields_info;
    for( auto& p : fields_info_next )
      p.name += "_next";
    UserData::FieldAccessor Uout = U.getAccessor( fields_info_next );

    auto fm_prim = PrimState::getFieldManager().get_id2index();
    auto fm_cons = ConsState::getFieldManager().get_id2index();
    
    // Create abstract temporary ghosted arrays for patches 
    PatchArray::Ref Ugroup_ = foreach_cell.reserve_patch_tmp("Ugroup", 2, 2, (ndim == 3)?2:0, fm_cons, State::N);
    PatchArray::Ref Qgroup_ = foreach_cell.reserve_patch_tmp("Qgroup", 2, 2, (ndim == 3)?2:0, fm_prim, State::N);
    
    timers.get("RadUpdate_euler_M1").start();

    ForeachCell::CellMetaData cellmetadata = foreach_cell.getCellMetaData();

    // Iterate over patches
    foreach_cell.foreach_patch( "RadUpdate_euler_M1::update",
      PATCH_LAMBDA( const ForeachCell::Patch& patch )
    {
      PatchArray Ugroup = patch.allocate_tmp(Ugroup_);
      PatchArray Qgroup = patch.allocate_tmp(Qgroup_);

      // Copy non ghosted array Uin into temporary ghosted Ugroup with two ghosts
      patch.foreach_cell(Ugroup, CELL_LAMBDA(const CellIndex& iCell_Ugroup)
      {
        copyGhostBlockCellData<ndim, State>(
          Uin, iCell_Ugroup, 
          cellmetadata,
          bc_manager,
          Ugroup);
      });

      patch.foreach_cell(Ugroup, CELL_LAMBDA(const CellIndex& iCell_Ugroup)
      { 
        compute_primitives<ndim, State>(params, Ugroup, iCell_Ugroup, Qgroup);
      });
      
      patch.foreach_cell( Uout.getShape(), CELL_LAMBDA(const CellIndex& iCell_Uout)
      {
        auto size = cellmetadata.getCellSize(iCell_Uout);

        ConsState u0{};
        getConservativeState<ndim>(Uin,  iCell_Uout, u0);
        setConservativeState<ndim>(Uout, iCell_Uout, u0);

        euler_updateRad<ndim, State>(params, IX, iCell_Uout, Uin, Qgroup, dt, size[IX], bc_manager, Uout);
        euler_updateRad<ndim, State>(params, IY, iCell_Uout, Uin, Qgroup, dt, size[IY], bc_manager, Uout);
        if(ndim==3)   
          euler_updateRad<ndim, State>(params, IZ, iCell_Uout, Uin, Qgroup, dt, size[IZ], bc_manager, Uout);       

      });
  });

    timers.get("RadUpdate_euler_M1").stop();
  }

private:
  ForeachCell& foreach_cell;
  Timers& timers;  
  RiemannParams params;
  BoundaryConditions bc_manager;
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::RadUpdateFactory, 
                  dyablo::RadUpdate_euler_M1<dyablo::RadState>, 
                  "RadUpdate_euler_M1")
