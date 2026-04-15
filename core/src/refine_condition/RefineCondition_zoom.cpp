#include "refine_condition/RefineCondition_helper.h"

#include "kokkos_shared.h"
#include "foreach_cell/ForeachCell.h"
#include "particles/ParticleUpdate.h"

namespace dyablo {

class RefineCondition_zoom_formula
{

public:
  struct Params
  {
    Params( ConfigMap& configMap ):
      ndim( configMap.getValue<int>("mesh", "ndim") ),
      xmax( configMap.getValue<real_t>("mesh", "xmax", 1.0) ), 
      ymax( configMap.getValue<real_t>("mesh", "ymax", 1.0) ),
      zmax( configMap.getValue<real_t>("mesh", "zmax", 1.0) ),
      center( configMap.getValue<real_t>("zoom", "center", 95.0) ),
      radius_list(configMap.getValue<std::vector<real_t>>("zoom", "radius", {}))
    {
    }

    int ndim;
    real_t xmax, ymax, zmax;
    real_t center;
    std::vector<real_t> radius_list;
  };

  enum VarIndex { Irho };

  RefineCondition_zoom_formula( const Params& params, const UserData& U, ScalarSimulationData& scalar_data )
    : ndim( params.ndim ),
      xmax(params.xmax), ymax(params.ymax), zmax(params.zmax),
      center( params.center ),
      radius_list(params.radius_list),
      Uin( U.getAccessor( {{"rho", Irho  }} ))
  {
    int index = scalar_data.hasValue<int>("zoom_radius_index") ? scalar_data.get<int>("zoom_radius_index") : 0;
    radius = radius_list[index];
    printf("Zoom : refine with radius=%f\n", radius);
  }


  template< int ndim >
  KOKKOS_INLINE_FUNCTION
  int getMarker( const ForeachCell::CellIndex& iCell, const ForeachCell::CellMetaData& cells ) const
  {

    auto pos = cells.getCellCenter( iCell );

    if( pos[IX] > center - radius && pos[IX] < center + radius &&
        pos[IY] > center - radius && pos[IY] < center + radius &&
        pos[IZ] > center - radius && pos[IZ] < center + radius ) {
        return RefineCondition::REFINE;
    }

  return RefineCondition::NOCHANGE;
  }

  private:
    int ndim;
    real_t xmax;
    real_t ymax;
    real_t zmax;
    real_t center;
    std::vector<real_t> radius_list;
    real_t radius;
    UserData::FieldAccessor Uin;
};

/// Alias for template specialization 
class RefineCondition_zoom
  : public RefineCondition_helper<RefineCondition_zoom_formula>
{
public:
   using RefineCondition_helper<RefineCondition_zoom_formula>::RefineCondition_helper;
};

} // namespace dyablo 

FACTORY_REGISTER( dyablo::RefineConditionFactory, dyablo::RefineCondition_zoom, "RefineCondition_zoom" );