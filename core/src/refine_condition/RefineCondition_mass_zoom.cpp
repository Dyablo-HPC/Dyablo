#include "refine_condition/RefineCondition_helper.h"

#include "kokkos_shared.h"
#include "foreach_cell/ForeachCell.h"
#include "particles/ParticleUpdate.h"

enum ZoomShape {
  ZS_SQUARE,
  ZS_CIRCLE 
};

template<>
inline named_enum<ZoomShape>::init_list named_enum<ZoomShape>::names() 
{
  return {
    {ZoomShape::ZS_SQUARE, "square"},
    {ZoomShape::ZS_CIRCLE, "circle"},
  };
}

namespace dyablo {

class RefineCondition_mass_zoom_formula
{

public:
  struct Params
  {
    Params( ConfigMap& configMap ):
      ndim( configMap.getValue<int>("mesh", "ndim") ),
      xmax( configMap.getValue<real_t>("mesh", "xmax", 1.0) ), 
      ymax( configMap.getValue<real_t>("mesh", "ymax", 1.0) ),
      zmax( configMap.getValue<real_t>("mesh", "zmax", 1.0) ),
      center(configMap.getValue<std::vector<real_t>>("zoom", "center", {10.0, 10.0, 10.0})),
      zoom_shape(configMap.getValue<ZoomShape>("zoom", "shape", ZS_SQUARE)),
      radius_list(configMap.getValue<std::vector<real_t>>("zoom", "radius", {})),
      mass_coarsen( configMap.getValue<real_t>("amr", "mass_coarsen", 0.1)),
      mass_refine( configMap.getValue<real_t>("amr", "mass_refine", 1.0)),
      level_zoom_min(configMap.getValue<uint32_t>("zoom", "level_zoom_min", 2)),
      level_zoom_max(configMap.getValue<uint32_t>("zoom", "level_zoom_max", 3))
    {
    }

    int ndim;
    real_t xmax, ymax, zmax;
    real_t mass_coarsen, mass_refine;
    uint32_t level_zoom_min, level_zoom_max;
    std::vector<real_t> center;
    ZoomShape zoom_shape;
    std::vector<real_t> radius_list;
    std::string rho_field_name = "rho";
  };

  enum VarIndex { Irho };

  RefineCondition_mass_zoom_formula( const Params& params, const UserData& U, ScalarSimulationData& scalar_data )
    : ndim( params.ndim ),
      xmax(params.xmax), ymax(params.ymax), zmax(params.zmax),
      center( params.center ),
      radius_list(params.radius_list),
      zoom_shape(params.zoom_shape),
      level_zoom_min(params.level_zoom_min),
      level_zoom_max(params.level_zoom_max),
      Uin( U.getAccessor( {{params.rho_field_name, Irho}} ))
  {
    int index = scalar_data.hasValue<int>("zoom_radius_index") ? scalar_data.get<int>("zoom_radius_index") : radius_list.size()-1;
    this->iter = scalar_data.hasValue<int>("iter") ? scalar_data.get<int>("iter") : 0;
    this->radius = radius_list[index];
    this->center_x = this->center[0];
    this->center_y = this->center[1];
    this->center_z = this->center[2];

    // Adapt mass thresholds to zoom levels.
    this->mass_coarsen = params.mass_coarsen / pow(2, 3*(level_zoom_max-level_zoom_min));
    this->mass_refine = params.mass_refine   / pow(2, 3*(level_zoom_max-level_zoom_min));

    if(iter==0)
      printf("Zoom iter=%d refine radius=%f center=(%f, %f, %f)\n", this->iter, this->radius, center_x, center_y, center_z);
  }

  template< int ndim >
  KOKKOS_INLINE_FUNCTION
  int getMarker( const ForeachCell::CellIndex& iCell, const ForeachCell::CellMetaData& cells ) const
  {
    auto pos = cells.getCellCenter( iCell );
    bool is_inside = false;

    // Square shape
    if(zoom_shape==ZS_SQUARE){
        is_inside = pos[IX] > center_x - radius && pos[IX] < center_x + radius &&
            pos[IY] > center_y - radius && pos[IY] < center_y + radius &&
            pos[IZ] > center_z - radius && pos[IZ] < center_z + radius;
    }
    // Circle shape
    else if(zoom_shape==ZS_CIRCLE){
        real_t dx = pos[IX] - center_x;
        real_t dy = pos[IY] - center_y;
        real_t dz = pos[IZ] - center_z;
        real_t distance = dx*dx + dy*dy + dz*dz;
        is_inside = distance < radius*radius;
    }

    int criterion = RefineCondition::NOCHANGE;

    if(is_inside){

      // When called from initial conditions
      if( iter==0 ) 
          criterion = RefineCondition::REFINE;   

      // Otherwise do as in refine condition mass
      else{

        auto size = cells.getCellSize(iCell);
        real_t local_mass = Uin.at(iCell, Irho) * size[IX]*size[IY]*(ndim == 3 ? size[IZ] : 1.0);

        if( local_mass > mass_refine )
          criterion = RefineCondition::REFINE;
        else if( local_mass <= mass_coarsen )
          criterion = RefineCondition::COARSEN;
        else
          criterion = RefineCondition::NOCHANGE;
        }
    }

  return criterion;
  }

  private:
    int ndim;
    real_t xmax;
    real_t ymax;
    real_t zmax;
    std::vector<real_t> center;
    std::vector<real_t> radius_list;
    real_t radius;
    real_t center_x;
    real_t center_y;
    real_t center_z;
    int zoom_shape;
    int iter;
    real_t mass_coarsen, mass_refine;
    uint32_t level_zoom_min, level_zoom_max;
    UserData::FieldAccessor Uin;
};

// Alias for template specialization 
class RefineCondition_mass_zoom
  : public RefineCondition_helper<RefineCondition_mass_zoom_formula>
{
protected:
  std::unique_ptr<ParticleUpdate> particle_update_density;

public:
   using RefineCondition_helper<RefineCondition_mass_zoom_formula>::RefineCondition_helper;

  RefineCondition_mass_zoom( ConfigMap& configMap,
                        ForeachCell& foreach_cell,
                        Timers& timers )
  : RefineCondition_helper( configMap, foreach_cell, timers )
  {
    std::string particle_update_density_id = configMap.getValue<std::string>("particles", "update_density", "none");
    particle_update_density = ParticleUpdateFactory::make_instance( particle_update_density_id,
      configMap,
      foreach_cell,
      timers
    );
  }

  void mark_cells( UserData& U, ScalarSimulationData& scalar_data )
  {

    // At iter=0, particles are not created yet
    int iter = scalar_data.hasValue<int>("iter") ? scalar_data.get<int>("iter") : 0;

    std::string field_name = "rho";
    if (iter>0 && particle_update_density) {
      if (!U.has_field("rho_g"))
        U.new_fields({"rho_g"});
      particle_update_density->update( U, scalar_data ); // FIXME: Second time calling NGP/CIC. Not useful?? 
      field_name = "rho_g";
    }

    refineCondition_formula_params.rho_field_name = field_name;

    RefineCondition_helper::mark_cells(U, scalar_data);

    if (iter>0 && particle_update_density)
      U.delete_field( field_name );
  }

};

} // namespace dyablo 

FACTORY_REGISTER( dyablo::RefineConditionFactory, dyablo::RefineCondition_mass_zoom, "RefineCondition_mass_zoom" );