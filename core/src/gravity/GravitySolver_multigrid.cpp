#include "GravitySolver_multigrid.h"

#include "morton_utils.h"
#include "utils/monitoring/Timers.h"
#include "mpi/GhostCommunicator.h"
#include "foreach_cell/ForeachCell_utils.h"
#include <mpi.h>

namespace dyablo { 

using GlobalArray = typename ForeachCell::CellArray_global;
using GhostedArray = typename ForeachCell::CellArray_global_ghosted;
using CellIndex = typename ForeachCell::CellIndex;


/**
 * @brief Structure storing all the necessary information for the 
 * resolution of the conjugate gradient
 **/
struct GravitySolver_multigrid::Data{
  ForeachCell& foreach_cell;
  
  Timers& timers;  

  int ndim;
  real_t xmin, ymin, zmin;
  real_t xmax, ymax, zmax;

  Kokkos::Array<BoundaryConditionType, 3> boundarycondition;

  bool cosmo_run;
  real_t four_Pi_G_physical;
  real_t MG_eps;
  uint32_t first_mpi_multigrid_level;
  level_t level_coarse, local_level_max_found, global_level_max_found;
  uint32_t Npre, Npost, Ncycles;

  Kokkos::View<uint32_t*> octs_per_level;
  Kokkos::View<uint32_t*> octs_intermediate_per_level;
  Kokkos::View<uint32_t*> ghosts_per_level;
  Kokkos::View<uint32_t*> ghosts_intermediate_per_level;
  Kokkos::View<uint32_t*> octs_per_level_count;
  Kokkos::View<uint32_t*> octs_intermediate_per_level_count;
  Kokkos::View<uint32_t*> ghosts_per_level_count;
  Kokkos::View<uint32_t*> ghosts_intermediate_per_level_count;

  UserData_fields::FieldAccessor U;
  UserData_fields::FieldAccessor Uintermediate;

};

GravitySolver_multigrid::GravitySolver_multigrid(
  ConfigMap& configMap,
  ForeachCell& foreach_cell,
  Timers& timers )
 : pdata(std::make_unique<Data>(Data 
    {
      foreach_cell,
      timers,
      configMap.getValue<int>("mesh", "ndim", 3),
      configMap.getValue<real_t>("mesh", "xmin", 0.0),
      configMap.getValue<real_t>("mesh", "ymin", 0.0),
      configMap.getValue<real_t>("mesh", "zmin", 0.0),
      configMap.getValue<real_t>("mesh", "xmax", 1.0),
      configMap.getValue<real_t>("mesh", "ymax", 1.0),
      configMap.getValue<real_t>("mesh", "zmax", 1.0),
      {
        configMap.getValue<BoundaryConditionType>("mesh","boundary_type_xmin", BC_ABSORBING),
        configMap.getValue<BoundaryConditionType>("mesh","boundary_type_ymin", BC_ABSORBING),
        configMap.getValue<BoundaryConditionType>("mesh","boundary_type_zmin", BC_ABSORBING)
      },
      configMap.getValue<bool>("cosmology", "active", false),
      -1.0, // gravity_constant 4*Pi*G, defined later
      configMap.getValue<real_t>("gravity", "MG_eps", 1E-2),
      configMap.getValue<uint32_t>("gravity", "first_mpi_multigrid_level", 2),
      4, 4, 4,    // level coarse, local_level_max_found, global_level_max_found
      configMap.getValue<uint32_t>("gravity", "Npre", 2),
      configMap.getValue<uint32_t>("gravity", "Npost", 1),
      configMap.getValue<uint32_t>("gravity", "Ncycles", 2),
    }))
{
  int ndim = configMap.getValue<int>("mesh", "ndim", 3);
  pdata->four_Pi_G_physical = configMap.getValue<real_t>("gravity", "4_Pi_G", 1.0);
  
  DYABLO_ASSERT_HOST_RELEASE( ndim == 3, "GravitySolver_mg can only run in 3D" )
  
  [[maybe_unused]] GravityType gtype = configMap.getValue<GravityType>("gravity", "gravity_type", GRAVITY_FIELD);
  DYABLO_ASSERT_HOST_RELEASE( gtype == GRAVITY_FIELD, "GravitySolver_mg must have gravity_type=field" );
}

GravitySolver_multigrid::~GravitySolver_multigrid()
{}

//namespace{

/**
 * @brief Computes the three-point finite-difference gradient over the entire domain.
 */
void GravitySolver_multigrid::gradient_3pt()
{
  auto& U = pdata->U;
  const auto& Uintermediate = pdata->Uintermediate;
  const auto iter_space = Uintermediate.getShape();
  const real_t xmin = pdata->xmin, ymin = pdata->ymin, zmin = pdata->zmin;
  const real_t xmax = pdata->xmax, ymax = pdata->ymax, zmax = pdata->zmax;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr Kokkos::Array< VarIndex, 3 > IG = {Igx, Igy, Igz};
  constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};

  foreach_cell.foreach_cell("Gravity_mg::construct_force_field", iter_space, 
    KOKKOS_LAMBDA(const CellIndex& iCell)
  { 
    const level_t level = cells.getLevel(iCell);
    const uint32_t nocts1d = 1u << level;
    const Kokkos::Array<real_t, 3> size = {
          (xmax-xmin)/(nocts1d * iter_space.bx), 
          (ymax-ymin)/(nocts1d * iter_space.by), 
          (zmax-zmin)/(nocts1d * iter_space.bz)
    };
    const real_t phi_C = U.at(iCell, Iphi);

    for ( ComponentIndex3D dir : {IX,IY,IZ} )
    {
      CellIndex::offset_t offset = {}; offset[dir] = -1;
      const CellIndex iCell_L = iCell.getNeighbor_ghost(offset, iter_space);
      offset[dir] = 1;
      const CellIndex iCell_R = iCell.getNeighbor_ghost(offset, iter_space);

      if (CellIndex::BIGGER == iCell_L.status)
      {
        real_t phi_L = U.at(iCell, IP[dir]);
        real_t phi_R = get_field_value(U, Uintermediate, iCell_R, Iphi);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        constexpr real_t f_L = 4./3.;
        constexpr real_t f_C = -1.0;
        constexpr real_t f_R = -1./3.;
        U.at(iCell, IG[dir]) = (f_L * phi_L + f_C * phi_C + f_R * phi_R)/size[dir];
      }
      else if (CellIndex::BIGGER == iCell_R.status)
      {
        real_t phi_L = get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = U.at(iCell, IP[dir]);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        constexpr real_t f_L = 1./3.;
        constexpr real_t f_C = 1.0;
        constexpr real_t f_R = -4./3.;
        U.at(iCell, IG[dir]) = (f_L * phi_L + f_C * phi_C + f_R * phi_R)/size[dir];
      }
      else // All cells at same level
      {
        real_t phi_L = get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = get_field_value(U, Uintermediate, iCell_R, Iphi);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        constexpr real_t f_L = 0.5;
        constexpr real_t f_R = -0.5;
        U.at(iCell, IG[dir]) = (f_L * phi_L + f_R * phi_R)/size[dir];
      }
    }
  });
}

/**
 * @brief Computes the five-point finite-difference gradient over the entire domain.
 */
void GravitySolver_multigrid::gradient_5pt()
{
  auto& U = pdata->U;
  const auto& Uintermediate = pdata->Uintermediate;
  const auto iter_space = Uintermediate.getShape();
  const real_t xmin = pdata->xmin, ymin = pdata->ymin, zmin = pdata->zmin;
  const real_t xmax = pdata->xmax, ymax = pdata->ymax, zmax = pdata->zmax;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr Kokkos::Array< VarIndex, 3 > IG = {Igx, Igy, Igz};
  constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};

  foreach_cell.foreach_cell("Gravity_mg::construct_force_field", iter_space, 
    KOKKOS_LAMBDA(const CellIndex& iCell)
  { 
    const level_t level = cells.getLevel(iCell);
    const uint32_t nocts1d = 1u << level;
    const Kokkos::Array<real_t, 3> size = {
          (xmax-xmin)/(nocts1d * iter_space.bx), 
          (ymax-ymin)/(nocts1d * iter_space.by), 
          (zmax-zmin)/(nocts1d * iter_space.bz)
    };
    const real_t phi_C = U.at(iCell, Iphi);

    for ( ComponentIndex3D dir : {IX,IY,IZ} )
    {
      CellIndex::offset_t offset = {}; offset[dir] = -1;
      const CellIndex iCell_L = iCell.getNeighbor_ghost(offset, iter_space);
      offset[dir] = -2;
      const CellIndex iCell_2L = iCell.getNeighbor_ghost(offset, iter_space);
      offset[dir] = 1;
      const CellIndex iCell_R = iCell.getNeighbor_ghost(offset, iter_space);
      offset[dir] = 2;
      const CellIndex iCell_2R = iCell.getNeighbor_ghost(offset, iter_space);

      if (CellIndex::BIGGER == iCell_L.status)
      {
        real_t phi_L = U.at(iCell, IP[dir]);
        real_t phi_R = get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = get_field_value(U, Uintermediate, iCell_2R, Iphi);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2R.is_boundary() ) phi_2R = 0.; 
        constexpr real_t f_L = 16./15.;
        constexpr real_t f_C = -0.5;
        constexpr real_t f_R = -2./3.;
        constexpr real_t f_2R = 1./10.;
        U.at(iCell, IG[dir]) = (f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R)/size[dir];
      }
      else if (CellIndex::BIGGER == iCell_R.status)
      {
        real_t phi_2L = get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = U.at(iCell, IP[dir]);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2L.is_boundary() ) phi_2L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        constexpr real_t f_2L = -1./10.;
        constexpr real_t f_L = 2./3.;
        constexpr real_t f_C = 0.5;
        constexpr real_t f_R = -16./15.;
        U.at(iCell, IG[dir]) = (f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R)/size[dir];
      }
      else if (CellIndex::BIGGER == iCell_2L.status)
      {
        real_t phi_2L = U.at(iCell_L, IP[dir]);
        real_t phi_L = get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = get_field_value(U, Uintermediate, iCell_2R, Iphi);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2L.is_boundary() ) phi_2L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2R.is_boundary() ) phi_2R = 0.; 
        constexpr real_t f_2L = -64./210.;
        constexpr real_t f_L = 1.;
        constexpr real_t f_C = -35./210.;
        constexpr real_t f_R = -126./210.;
        constexpr real_t f_2R = 15./210.;
        U.at(iCell, IG[dir]) = (f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R)/size[dir];
      }
      else if (CellIndex::BIGGER == iCell_2R.status)
      {
        real_t phi_2L = get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = U.at(iCell_R, IP[dir]);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2L.is_boundary() ) phi_2L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2R.is_boundary() ) phi_2R = 0.; 
        constexpr real_t f_2L = -15./210.;
        constexpr real_t f_L = 126./210.;
        constexpr real_t f_C = 35./210.;
        constexpr real_t f_R = -1.;
        constexpr real_t f_2R = 64./210.;
        U.at(iCell, IG[dir]) = (f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R)/size[dir];
      }
      else // All cells at same level
      {
        real_t phi_2L = get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = get_field_value(U, Uintermediate, iCell_2R, Iphi);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2L.is_boundary() ) phi_2L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2R.is_boundary() ) phi_2R = 0.; 
        constexpr real_t f_2L = -1./12.;
        constexpr real_t f_L = 2./3.;
        constexpr real_t f_R = -2./3.;
        constexpr real_t f_2R = 1./12.;
        U.at(iCell, IG[dir]) = (f_2L * phi_2L + f_L * phi_L + f_R * phi_R + f_2R * phi_2R)/size[dir];
      }
    }
  });
}

/**
 * @brief Computes the seven-point finite-difference gradient over the entire domain.
 */
void GravitySolver_multigrid::gradient_7pt()
{
  auto& U = pdata->U;
  const auto& Uintermediate = pdata->Uintermediate;
  const auto iter_space = Uintermediate.getShape();
  const real_t xmin = pdata->xmin, ymin = pdata->ymin, zmin = pdata->zmin;
  const real_t xmax = pdata->xmax, ymax = pdata->ymax, zmax = pdata->zmax;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr Kokkos::Array< VarIndex, 3 > IG = {Igx, Igy, Igz};
  constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};

  foreach_cell.foreach_cell("Gravity_mg::construct_force_field", iter_space, 
    KOKKOS_LAMBDA(const CellIndex& iCell)
  { 
    const level_t level = cells.getLevel(iCell);
    const uint32_t nocts1d = 1u << level;
    const Kokkos::Array<real_t, 3> size = {
          (xmax-xmin)/(nocts1d * iter_space.bx), 
          (ymax-ymin)/(nocts1d * iter_space.by), 
          (zmax-zmin)/(nocts1d * iter_space.bz)
    };
    const real_t phi_C = U.at(iCell, Iphi);

    for ( ComponentIndex3D dir : {IX,IY,IZ} )
    {
      CellIndex::offset_t offset = {}; offset[dir] = -1;
      const CellIndex iCell_L = iCell.getNeighbor_ghost(offset, iter_space);
      offset[dir] = -2;
      const CellIndex iCell_2L = iCell.getNeighbor_ghost(offset, iter_space);
      offset[dir] = -3;
      const CellIndex iCell_3L = iCell.getNeighbor_ghost(offset, iter_space);
      offset[dir] = 1;
      const CellIndex iCell_R = iCell.getNeighbor_ghost(offset, iter_space);
      offset[dir] = 2;
      const CellIndex iCell_2R = iCell.getNeighbor_ghost(offset, iter_space);
      offset[dir] = 3;
      const CellIndex iCell_3R = iCell.getNeighbor_ghost(offset, iter_space);

      if (CellIndex::BIGGER == iCell_L.status)
      {
        real_t phi_L = U.at(iCell, IP[dir]);
        real_t phi_R = get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = get_field_value(U, Uintermediate, iCell_2R, Iphi);
        real_t phi_3R = get_field_value(U, Uintermediate, iCell_3R, Iphi);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2R.is_boundary() ) phi_2R = 0.; 
        if( BC_ABSORBING == boundarycondition[dir] && iCell_3R.is_boundary() ) phi_3R = 0.; 
        constexpr real_t f_L = 192./210.;
        constexpr real_t f_C = -35./210.;
        constexpr real_t f_R = -1.;
        constexpr real_t f_2R = 63./210.;
        constexpr real_t f_3R = -10./210.;
        U.at(iCell, IG[dir]) = (f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R + f_3R * phi_3R)/size[dir];
      }
      else if (CellIndex::BIGGER == iCell_R.status)
      {
        real_t phi_3L = get_field_value(U, Uintermediate, iCell_3L, Iphi);
        real_t phi_2L = get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = U.at(iCell, IP[dir]);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_3L.is_boundary() ) phi_3L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2L.is_boundary() ) phi_2L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        constexpr real_t f_3L = 10./210.;
        constexpr real_t f_2L = -63./210.;
        constexpr real_t f_L = 1.;
        constexpr real_t f_C = 35./210.;
        constexpr real_t f_R = -192./210.;
        U.at(iCell, IG[dir]) = (f_3L * phi_3L + f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R)/size[dir];
      }
      else if (CellIndex::BIGGER == iCell_2L.status)
      {
        real_t phi_2L = U.at(iCell_L, IP[dir]);
        real_t phi_L = get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = get_field_value(U, Uintermediate, iCell_2R, Iphi);
        real_t phi_3R = get_field_value(U, Uintermediate, iCell_3R, Iphi);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2L.is_boundary() ) phi_2L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2R.is_boundary() ) phi_2R = 0.; 
        if( BC_ABSORBING == boundarycondition[dir] && iCell_3R.is_boundary() ) phi_3R = 0.; 
        constexpr real_t f_2L = -256./1260.;
        constexpr real_t f_L = 945./1260.;
        constexpr real_t f_C = 210./1260.;
        constexpr real_t f_R = -1134./1260.;
        constexpr real_t f_2R = 270./1260.;
        constexpr real_t f_3R = -35./1260.;
        U.at(iCell, IG[dir]) = (f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R + f_3R * phi_3R)/size[dir];
      }
      else if (CellIndex::BIGGER == iCell_2R.status)
      {
        real_t phi_3L = get_field_value(U, Uintermediate, iCell_3L, Iphi);
        real_t phi_2L = get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = U.at(iCell_R, IP[dir]);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_3L.is_boundary() ) phi_3L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2L.is_boundary() ) phi_2L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2R.is_boundary() ) phi_2R = 0.; 
        constexpr real_t f_3L = 35./1260.;
        constexpr real_t f_2L = -270./1260.;
        constexpr real_t f_L = 1134./1260.;
        constexpr real_t f_C = -210./1260.;
        constexpr real_t f_R = -945./1260.;
        constexpr real_t f_2R = 256./1260.;
        U.at(iCell, IG[dir]) = (f_3L * phi_3L + f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R)/size[dir];
      }
      else if (CellIndex::BIGGER == iCell_3L.status)
      {
        real_t phi_3L = U.at(iCell_2L, IP[dir]);
        real_t phi_2L = get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = get_field_value(U, Uintermediate, iCell_2R, Iphi);
        real_t phi_3R = get_field_value(U, Uintermediate, iCell_3R, Iphi);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2L.is_boundary() ) phi_2L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2R.is_boundary() ) phi_2R = 0.; 
        if( BC_ABSORBING == boundarycondition[dir] && iCell_3R.is_boundary() ) phi_3R = 0.; 
        constexpr real_t f_3L = 1024./13860.;
        constexpr real_t f_2L = -3465./13860.;
        constexpr real_t f_L = 11550./13860.;
        constexpr real_t f_C = -924./13860.;
        constexpr real_t f_R = -9900./13860.;
        constexpr real_t f_2R = 1925./13860.;
        constexpr real_t f_3R = -210./13860.;
        U.at(iCell, IG[dir]) = (f_3L * phi_3L + f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R + f_3R * phi_3R)/size[dir];
      }
      else if (CellIndex::BIGGER == iCell_3R.status)
      {
        real_t phi_3L = get_field_value(U, Uintermediate, iCell_3L, Iphi);
        real_t phi_2L = get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = get_field_value(U, Uintermediate, iCell_2R, Iphi);
        real_t phi_3R = U.at(iCell_2R, IP[dir]);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_3L.is_boundary() ) phi_3L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2L.is_boundary() ) phi_2L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2R.is_boundary() ) phi_2R = 0.; 
        if( BC_ABSORBING == boundarycondition[dir] && iCell_3R.is_boundary() ) phi_3R = 0.; 
        constexpr real_t f_3L = 210./13860.;
        constexpr real_t f_2L = -1925./13860.;
        constexpr real_t f_L = 9900./13860.;
        constexpr real_t f_C = 924./13860.;
        constexpr real_t f_R = -11550./13860.;
        constexpr real_t f_2R = 3465./13860.;
        constexpr real_t f_3R = -1024./13860.;
        U.at(iCell, IG[dir]) = (f_3L * phi_3L + f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R + f_3R * phi_3R)/size[dir];
      }
      else // All cells at same level
      {
        real_t phi_3L = get_field_value(U, Uintermediate, iCell_3L, Iphi);
        real_t phi_2L = get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = get_field_value(U, Uintermediate, iCell_2R, Iphi);
        real_t phi_3R = get_field_value(U, Uintermediate, iCell_3R, Iphi);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_3L.is_boundary() ) phi_3L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2L.is_boundary() ) phi_2L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2R.is_boundary() ) phi_2R = 0.; 
        if( BC_ABSORBING == boundarycondition[dir] && iCell_3R.is_boundary() ) phi_3R = 0.; 
        constexpr real_t f_3L = 1./60.;
        constexpr real_t f_2L = -9./60.;
        constexpr real_t f_L = 45./60.;
        constexpr real_t f_R = -45./60.;
        constexpr real_t f_2R = 9./60.;
        constexpr real_t f_3R = -1./60.;
        U.at(iCell, IG[dir]) = (f_3L * phi_3L + f_2L * phi_2L + f_L * phi_L + f_R * phi_R + f_2R * phi_2R + f_3R * phi_3R)/size[dir];
      }
    }
  });
}


void GravitySolver_multigrid::initialise_rhs(UserData& U_, const GhostCommPair& ghost_comms, ScalarSimulationData& scalar_data) 
{
  ForeachCell& foreach_cell = pdata->foreach_cell;
  auto& U = pdata->U;
  auto& Uintermediate = pdata->Uintermediate;
  const auto iter_space = Uintermediate.getShape();
  const int mpi_rank = foreach_cell.get_amr_mesh().getRank();
  const level_t level_coarse = pdata->level_coarse;
  const level_t global_max_level_found = pdata->global_level_max_found;
  constexpr bool nonGhosts = false;
  constexpr bool Intermediates = true;

  // Compute rho mean
  real_t rho_mean = 0.;
  const real_t xmin(pdata->xmin), ymin(pdata->ymin), zmin(pdata->zmin);
  const real_t xmax(pdata->xmax), ymax(pdata->ymax), zmax(pdata->zmax);
  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  
  foreach_cell.reduce_cell("Compute rho_mean", iter_space,
    KOKKOS_LAMBDA(const CellIndex & iCell, real_t & update_rhomean)
  {
    const level_t level = cells.getLevel(iCell);
    const uint32_t nocts1d = 1u << level;
    const Kokkos::Array<real_t, 3> size = {
          (xmax-xmin)/(nocts1d * iter_space.bx), 
          (ymax-ymin)/(nocts1d * iter_space.by), 
          (zmax-zmin)/(nocts1d * iter_space.bz)
    };
    const real_t rhoi = U.at(iCell, Irho);
    update_rhomean += rhoi * size[IX] * size[IY] * size[IZ];
  }, Kokkos::Sum<real_t>(rho_mean));
  const real_t Vtot = (xmax - xmin) * (ymax - ymin) * (zmax - zmin);
  rho_mean = MPI_Allreduce_scalar(rho_mean) / Vtot;
  if (mpi_rank == 0) printf("rhomean = %.5e\n", rho_mean);

  const bool cosmo_run = pdata->cosmo_run;
  real_t aexp = 1.;
  if( cosmo_run )
    aexp = scalar_data.get<real_t>("aexp");
  const real_t four_Pi_G = Units::physical_to_supercomoving<decltype(Units::NEWTON_G())>(pdata->four_Pi_G_physical, aexp);

  // Compute rho on intermediate levels
  for( level_t level = level_coarse + 1; level <= global_max_level_found; level++ )
    restriction_from_children<Target::LEAVES>(level_coarse, level, kokkos_array<int>(Irho), kokkos_array<int>(Irho));
  for( level_t level = level_coarse; level < global_max_level_found; level++ )
    reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"rho"}, ghost_comms.blockwide);

  // Compute RHS
  foreach_cell.foreach_cell("Set RHS of Laplacian, based on rho", iter_space,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    U.at(iCell, Irhs) = b(U, iCell, rho_mean, four_Pi_G);
  });
  const auto octs_intermediate = get_subview_octs<Target::INTERMEDIATES>(level_coarse, global_max_level_found);
  foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>( "Set RHS of Laplacian, based on rho", iter_space, octs_intermediate,
    KOKKOS_LAMBDA(const CellIndex& iCell)
  {
    Uintermediate.at( iCell, Irhs ) = b(Uintermediate, iCell, rho_mean, four_Pi_G);
  }); 
}

/**
 * @brief Initializes the left-hand side (solution) from the right-hand side for a Poisson problem.
 * 
 * This function sets the initial guess for the solution of a Poisson equation
 * by applying a simple scaling factor to the right-hand side values.
 * It supports selective initialization over different target cell types 
 * (leaves, intermediates, ghosts) depending on the compile-time `target`.
 * 
 * The scaling factor is derived from a finite difference approximation of the Laplacian operator.
 * 
 * @tparam target The subset of grid cells (e.g., leaves, intermediates, ghosts) to be initialized.
 * @param level The grid level at which the initialization is applied.
 */
template <Target target>
void GravitySolver_multigrid::initialise_lhs_from_rhs(const level_t level)
{
  auto& U = pdata->U;
  auto& Uintermediate = pdata->Uintermediate;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const auto iter_space = Uintermediate.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  constexpr bool nonGhosts = false;
  constexpr bool Ghosts = true;
  constexpr bool Leaves = false;
  constexpr bool Intermediates = true;
  

  const real_t factor = - 1.0 / (2.0 / (size[IX]*size[IX]) + 2.0 / (size[IY]*size[IY]) + 2.0 / (size[IZ]*size[IZ]));

  if constexpr (target == Target::LEAVES || target == Target::BOTH || target == Target::ALL_LEAVES || target == Target::ALL) 
  {
    const auto octs = get_subview_octs<Target::LEAVES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Initialise potential", iter_space, octs,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      U.at(iCell, Isolution) = U.at(iCell, Irhs) * factor;
    });
  }

  if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH || target == Target::ALL_INTERMEDIATES || target == Target::ALL) 
  {
    const auto octs_intermediate = get_subview_octs<Target::INTERMEDIATES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Initialise potential", iter_space, octs_intermediate,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      Uintermediate.at(iCell, Isolution) = Uintermediate.at(iCell, Irhs) * factor;
    });
  }

  if constexpr (target == Target::GHOST_LEAVES || target == Target::BOTH_GHOSTS || target == Target::ALL_LEAVES || target == Target::ALL) 
  {
    const auto octs_ghost = get_subview_octs<Target::GHOST_LEAVES>(level);
    foreach_cell.foreach_cell_in_octants<Ghosts, Leaves>("Initialise potential", iter_space, octs_ghost,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      U.at(iCell, Isolution) = U.at(iCell, Irhs) * factor;
    });
  }

  if constexpr (target == Target::GHOST_INTERMEDIATES || target == Target::BOTH_GHOSTS || target == Target::ALL_INTERMEDIATES || target == Target::ALL) 
  {
    const auto octs_intermediate_ghost = get_subview_octs<Target::GHOST_INTERMEDIATES>(level);
    foreach_cell.foreach_cell_in_octants<Ghosts, Intermediates>("Initialise potential", iter_space, octs_intermediate_ghost,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      Uintermediate.at(iCell, Isolution) = Uintermediate.at(iCell, Irhs) * factor;
    }); 
  }
};

/**
 * @brief Performs multigrid restriction from finer to coarser grid levels.
 * 
 * This method transfers data from finer (child) cells to coarser (parent) cells across
 * the specified multigrid levels using the restriction operator. It accumulates contributions 
 * from child cells into their corresponding parent cells. Only non-ghost cells are considered
 * for restriction.
 * 
 * The restriction operation supports applying to leaf, intermediate, or both types of cells, 
 * determined by the `target` template parameter.
 * 
 * @tparam target Specifies the target cell types to apply the restriction to 
 *         (LEAVES, INTERMEDIATES, or BOTH).
 * @tparam Integer_t The type used for indexing field components.
 * @tparam N The number of field components being restricted.
 * 
 * @param level_stop The coarsest grid level (restriction target).
 * @param level_start The finest grid level (restriction source).
 * @param iFields_children Array of field indices to restrict from (fine level).
 * @param iFields_parents Array of field indices to restrict to (coarse level).
 */
template< Target target, typename Integer_t, size_t N >
void GravitySolver_multigrid::restriction_from_children(const level_t level_stop, const level_t level_start, const Kokkos::Array<Integer_t, N>& iFields_children, const Kokkos::Array<Integer_t, N>& iFields_parents) 
{
  if constexpr (target > Target::BOTH)
    static_assert(target <= Target::BOTH, "Restriction only supports LEAVES, INTERMEDIATES or BOTH targets");

  auto& U = pdata->U;
  auto& Uintermediate = pdata->Uintermediate;
  const auto iter_space = Uintermediate.getShape();
  ForeachCell& foreach_cell = pdata->foreach_cell;
  constexpr real_t inv_ns = 1./8.; 
  constexpr bool nonGhosts = false;
  constexpr bool Leaves = false;
  constexpr bool Intermediates = true;

  if constexpr (target == Target::LEAVES || target == Target::BOTH)
  {
    const auto octs = get_subview_octs<Target::LEAVES>(level_start);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>( "Restrict", iter_space, octs,
      KOKKOS_LAMBDA( CellIndex& iCell)
    {
      Kokkos::Array<real_t, N> factor_init;
      for (size_t i(0ul); i < N; i++)
        factor_init[i] = U.at(iCell, iFields_children[i]) * inv_ns;

      accumulate_up_tree(Uintermediate, iCell, iter_space, level_stop, level_start, factor_init, inv_ns, iFields_parents);
    }); 
  }
  if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH) 
  {
    const auto octs_intermediate = get_subview_octs<Target::INTERMEDIATES>(level_start);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>( "Restrict", iter_space, octs_intermediate,
      KOKKOS_LAMBDA( CellIndex& iCell)
    {
      Kokkos::Array<real_t, N> factor_init;
      for (size_t i(0ul); i < N; i++)
        factor_init[i] = Uintermediate.at(iCell, iFields_children[i]) * inv_ns;

      accumulate_up_tree(Uintermediate, iCell, iter_space, level_stop, level_start, factor_init, inv_ns, iFields_parents);
    }); 
  }
}

/**
 * @brief Propagates and accumulates values up the multigrid tree hierarchy.
 * 
 * Starting from a fine cell, this function recursively walks up the multigrid tree 
 * to its coarser ancestors (up to a specified level), applying a decaying contribution 
 * to corresponding fields in each parent cell. It uses atomic additions to safely accumulate 
 * values in parallel computations.
 * 
 * This function is typically used during restriction operations.
 * 
 * @tparam N The number of fields to process.
 * 
 * @param U[in,out] Field accessor used to read and update field values.
 * @param iCell[in,out] The current cell index (will be updated as it walks up the tree).
 * @param iter_space[in] The iteration space that defines the shape of the grid.
 * @param level_stop[in] The target (coarsest) level to stop accumulation.
 * @param level_start[in] The starting (finest) level to begin accumulation.
 * @param factor_init[in] Initial contribution values for each field.
 * @param factor_decay[in] The factor by which contributions decay at each level.
 * @param iFields[in] Array of field indices corresponding to each value in `factor_init`.
 */
template <size_t N>
KOKKOS_INLINE_FUNCTION
void GravitySolver_multigrid::accumulate_up_tree(
    const UserData_fields::FieldAccessor& U,
    CellIndex& iCell,
    const Shape_t& iter_space,
    const level_t level_stop,
    const level_t level_start,
    const Kokkos::Array<real_t, N>& factor_init,
    const real_t factor_decay,
    const Kokkos::Array<int, N>& iFields)
{
  CellIndex iCell_p;
  Kokkos::Array<real_t, N> factor = factor_init;
  for (level_t level_diff(0); level_diff < level_start - level_stop; level_diff++)
  {
    iCell_p = iCell.getParent(iter_space);
    for (size_t i(0ul); i < N; i++)
    {
      Kokkos::atomic_add(&U.at(iCell_p, iFields[i]), factor[i]);
      factor[i] *= factor_decay;
    }
    iCell = std::move(iCell_p);
  }
}

/**
 * @brief Copies multiple field components from source to destination across multigrid levels.
 * 
 * This method transfers data between specified field components (e.g., solution, residual)
 * within a range of multigrid levels. Copy operations are selectively applied to different
 * categories of grid cells (leaves, intermediates, ghosts) based on the `target` template parameter.
 * 
 * @tparam target Specifies which cell types (e.g., leaves, intermediates, ghosts) to process.
 * @tparam T The type used to index field components.
 * @tparam N The number of field components to copy.
 * @param level_min The minimum grid level to include.
 * @param level_max The maximum grid level to include.
 * @param iFields_src Array of field indices from which to copy.
 * @param iFields_dst Array of field indices to which to copy.
 */
template <Target target, typename T, size_t N>
void GravitySolver_multigrid::copy_multigrid_fields(const level_t level_min, const level_t level_max, const Kokkos::Array<T, N>& iFields_src, const Kokkos::Array<T, N>& iFields_dst)
{
  auto& U = pdata->U;
  auto& Uintermediate = pdata->Uintermediate;
  const auto iter_space = Uintermediate.getShape();
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  constexpr bool nonGhosts = false;
  constexpr bool Ghosts = true;
  constexpr bool Leaves = false;
  constexpr bool Intermediates = true;

  if constexpr (target == Target::LEAVES || target == Target::BOTH || target == Target::ALL_LEAVES || target == Target::ALL) 
  {
    const auto octs = get_subview_octs<Target::LEAVES>(level_min, level_max);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Fill leaves", iter_space, octs,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      for (size_t i(0ul); i < N; i++)
        U.at(iCell, iFields_dst[i]) = U.at(iCell, iFields_src[i]);
    });
  }
  
  if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH || target == Target::ALL_INTERMEDIATES || target == Target::ALL) 
  {
    const auto octs_intermediate = get_subview_octs<Target::INTERMEDIATES>(level_min, level_max);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Fill intermediates", iter_space, octs_intermediate,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      for (size_t i(0ul); i < N; i++)
        Uintermediate.at(iCell, iFields_dst[i]) = Uintermediate.at(iCell, iFields_src[i]);
    });
  }

  if constexpr (target == Target::GHOST_LEAVES || target == Target::BOTH_GHOSTS || target == Target::ALL_LEAVES || target == Target::ALL) 
  {
    const auto octs = get_subview_octs<Target::GHOST_LEAVES>(level_min, level_max);
    foreach_cell.foreach_cell_in_octants<Ghosts, Leaves>("Fill ghost leaves", iter_space, octs,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      for (size_t i(0ul); i < N; i++)
        U.at(iCell, iFields_dst[i]) = U.at(iCell, iFields_src[i]);
    });
  }

  if constexpr (target == Target::GHOST_INTERMEDIATES || target == Target::BOTH_GHOSTS || target == Target::ALL_INTERMEDIATES || target == Target::ALL) 
  {
    const auto octs_intermediate = get_subview_octs<Target::GHOST_INTERMEDIATES>(level_min, level_max);
    foreach_cell.foreach_cell_in_octants<Ghosts, Intermediates>("Fill ghost intermediates", iter_space, octs_intermediate,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      for (size_t i(0ul); i < N; i++)
        Uintermediate.at(iCell, iFields_dst[i]) = Uintermediate.at(iCell, iFields_src[i]);
    });
  }

};


/**
 * @brief Fill specified multigrid fields with given values over a range of grid levels.
 * 
 * This templated function sets the values of selected fields on either leaf cells,
 * intermediate cells, or their ghost counterparts, within a specified level range.
 * 
 * The function supports multiple target cell sets defined by the `target` template parameter:
 * - LEAVES: Regular leaf cells
 * - INTERMEDIATES: Intermediate cells
 * - GHOST_LEAVES: Ghost cells associated with leaves
 * - GHOST_INTERMEDIATES: Ghost cells associated with intermediates
 * - BOTH and BOTH_GHOSTS: Combinations of the above
 * - ALL, ALL_LEAVES, ALL_INTERMEDIATES: Convenience aliases to cover multiple categories
 * 
 * For each targeted cell set and level range, the corresponding fields indexed by `iFields`
 * are set to the corresponding values from `values`.
 * 
 * @tparam target       The target cell type(s) to fill (e.g., LEAVES, INTERMEDIATES, BOTH, etc.)
 * @tparam Integer_t    Integer type for field indices
 * @tparam Real_t       Numeric type for field values
 * @tparam N            Number of fields to fill
 * 
 * @param[in] min_level Minimum grid level to fill (inclusive)
 * @param[in] max_level Maximum grid level to fill (inclusive)
 * @param[in] iFields   Array of field indices specifying which fields to fill
 * @param[in] values    Array of values corresponding to each field index
 * 
 * @note This function modifies the internal data arrays `pdata->U` and `pdata->Uintermediate` 
 *       directly by writing the specified values.
 */
template <Target target, typename Integer_t, typename Real_t, size_t N>
void GravitySolver_multigrid::fill_multigrid_fields(const level_t min_level, const level_t max_level, const Kokkos::Array<Integer_t, N>& iFields, const Kokkos::Array<Real_t, N>& values)
{
  auto& U = pdata->U;
  auto& Uintermediate = pdata->Uintermediate;
  const auto iter_space = Uintermediate.getShape();
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  constexpr bool nonGhosts = false;
  constexpr bool Ghosts = true;
  constexpr bool Leaves = false;
  constexpr bool Intermediates = true;

  if constexpr (target == Target::LEAVES || target == Target::BOTH || target == Target::ALL_LEAVES || target == Target::ALL) 
  {
    const auto octs = get_subview_octs<Target::LEAVES>(min_level, max_level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Fill leaves", iter_space, octs,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      for (size_t i(0ul); i < N; i++)
        U.at(iCell, iFields[i]) = values[i];
    });
  }
  
  if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH || target == Target::ALL_INTERMEDIATES || target == Target::ALL) 
  {
    const auto octs_intermediate = get_subview_octs<Target::INTERMEDIATES>(min_level, max_level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Fill intermediates", iter_space, octs_intermediate,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      for (size_t i(0ul); i < N; i++)
        Uintermediate.at(iCell, iFields[i]) = values[i];
    });
  }

  if constexpr (target == Target::GHOST_LEAVES || target == Target::BOTH_GHOSTS || target == Target::ALL_LEAVES || target == Target::ALL) 
  {
    const auto octs = get_subview_octs<Target::GHOST_LEAVES>(min_level, max_level);
    foreach_cell.foreach_cell_in_octants<Ghosts, Leaves>("Fill ghost leaves", iter_space, octs,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      for (size_t i(0ul); i < N; i++)
        U.at(iCell, iFields[i]) = values[i];
    });
  }

  if constexpr (target == Target::GHOST_INTERMEDIATES || target == Target::BOTH_GHOSTS || target == Target::ALL_INTERMEDIATES || target == Target::ALL) 
  {
    const auto octs_intermediate = get_subview_octs<Target::GHOST_INTERMEDIATES>(min_level, max_level);
    foreach_cell.foreach_cell_in_octants<Ghosts, Intermediates>("Fill ghost intermediates", iter_space, octs_intermediate,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      for (size_t i(0ul); i < N; i++)
        Uintermediate.at(iCell, iFields[i]) = values[i];
    });
  }
}

template<typename Array_t>
KOKKOS_INLINE_FUNCTION
real_t GravitySolver_multigrid::get_field_value(const Array_t& U, const Array_t& Uintermediate, const CellIndex& iCell, const VarIndex var_index)
{
  return iCell.iOct.isIntermediate ? Uintermediate.at(iCell, var_index) : U.at(iCell, var_index);
}


template <typename Array_t>
KOKKOS_INLINE_FUNCTION
real_t GravitySolver_multigrid::operator_uniform_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition) 
{
  constexpr real_t f_L = 1.0;
  constexpr real_t f_C = -2.0;
  constexpr real_t f_R = 1.0;
  const real_t phi_C = get_field_value(U, Uintermediate, iCell, Isolution);

  real_t result(0.);
  for ( ComponentIndex3D dir : {IX,IY,IZ} )
  {
    CellIndex::offset_t offset = {}; offset[dir] = -1;
    const CellIndex iCell_L = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
    offset[dir] = 1;
    const CellIndex iCell_R = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
    DYABLO_ASSERT_KOKKOS_DEBUG( iCell_L.level_diff() >= 0, "Cannot have smaller neighbor" );
    DYABLO_ASSERT_KOKKOS_DEBUG( iCell_R.level_diff() >= 0, "Cannot have smaller neighbor" );
    real_t phi_L = get_field_value(U, Uintermediate, iCell_L, Isolution);
    real_t phi_R = get_field_value(U, Uintermediate, iCell_R, Isolution);
    if ( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0;
    if ( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0;
    result += (f_L*phi_L + f_C*phi_C + f_R*phi_R) / (size[dir] * size[dir]);
  }
  return result;
}

template <typename Array_t>
KOKKOS_INLINE_FUNCTION
real_t GravitySolver_multigrid::operator_leaves_amr_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition) 
{
  constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};
  const real_t phi_C = U.at(iCell, Isolution);
  real_t result(0.);
  for ( ComponentIndex3D dir : {IX,IY,IZ} )
  {
    CellIndex::offset_t offset = {}; offset[dir] = -1;
    const CellIndex iCell_L = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
    offset[dir] = 1;
    const CellIndex iCell_R = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
    DYABLO_ASSERT_KOKKOS_DEBUG( iCell_L.level_diff() >= 0, "Cannot have smaller neighbor" );
    DYABLO_ASSERT_KOKKOS_DEBUG( iCell_R.level_diff() >= 0, "Cannot have smaller neighbor" );
    real_t phi_L(0.), phi_R(0.), f_L(0.), f_C(0.), f_R(0.);
    if (CellIndex::BIGGER == iCell_L.status)
    {
      phi_L = U.at(iCell, IP[dir]);
      phi_R = get_field_value(U, Uintermediate, iCell_R, Isolution);
      f_L = 8.0/3.0;
      f_C = -4.0;
      f_R = 4.0/3.0;
    }
    else if (CellIndex::BIGGER == iCell_R.status)
    {
      phi_L = get_field_value(U, Uintermediate, iCell_L, Isolution);
      phi_R = U.at(iCell, IP[dir]);
      f_L = 4.0/3.0;
      f_C = -4.0;
      f_R = 8.0/3.0;
    }
    else
    {
      phi_L = get_field_value(U, Uintermediate, iCell_L, Isolution);
      phi_R = get_field_value(U, Uintermediate, iCell_R, Isolution);
      f_L = 1.0;
      f_C = -2.0;
      f_R = 1.0;
    }
    if ( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0;
    if ( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0;
    result += (f_L*phi_L + f_C*phi_C + f_R*phi_R) / (size[dir] * size[dir]);
  }
  return result;
}

template <typename Array_t>
KOKKOS_INLINE_FUNCTION
real_t GravitySolver_multigrid::operator_intermediate_amr_correction_kernel(const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask) 
{
  real_t result(0.);
  const real_t phi_C = Uintermediate.at(iCell, Isolution);
  for ( ComponentIndex3D dir : {IX,IY,IZ} )
  {
    real_t a(1.0), b(1.0), phi_L(0.), phi_R(0.), f_L(0.), f_C(0.), f_R(0.);
    CellIndex::offset_t offset = {}; offset[dir] = -1;
    const CellIndex iCell_L = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
    offset[dir] = 1;
    const CellIndex iCell_R = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
    if (!iCell_L.iOct.isIntermediate)
    {
      f_L = 8.0/3.0;
      f_C = -4.0;
      f_R = 4.0/3.0;
      phi_L = 0.0;
      phi_R = Uintermediate.at(iCell_R, Isolution);
    }
    else if (!iCell_R.iOct.isIntermediate)
    {
      f_L = 4.0/3.0;
      f_C = -4.0;
      f_R = 8.0/3.0;
      phi_L = Uintermediate.at(iCell_L, Isolution);
      phi_R = 0.0;
    }
    else
    {
      const real_t neighbor_mask_L = Uintermediate.at(iCell_L, Imask);
      const real_t neighbor_mask_R = Uintermediate.at(iCell_R, Imask);
      if (neighbor_mask_L <= 0.) 
      {
        a = mask / (mask - neighbor_mask_L);
        phi_L = 0.0;
      } //else if (neighbor_mask_L < 1) a = 1;  // First-order reconstruction 
      else 
      {
        a = 1.0;
        phi_L = Uintermediate.at(iCell_L, Isolution);
      }
      if (neighbor_mask_R <= 0.) 
      {
        b = mask / (mask - neighbor_mask_R);
        phi_R = 0.0;
      } //else if (neighbor_mask_R < 1) b = 1;  // First-order reconstruction 
      else 
      {
        b = 1.0;
        phi_R = Uintermediate.at(iCell_R, Isolution);
      }
      f_L = 2.0 / (a * (a + b));
      f_R = 2.0 / (b * (a + b));
      f_C = -2.0 / (a * b);
    }
    if (boundarycondition[dir] == BC_ABSORBING && iCell_L.is_boundary()) phi_L = 0.;
    if (boundarycondition[dir] == BC_ABSORBING && iCell_R.is_boundary()) phi_R = 0.;

    result += (f_L*phi_L + f_C*phi_C + f_R*phi_R) / (size[dir] * size[dir]);
  }
  return result;
}

template <typename Array_t>
KOKKOS_INLINE_FUNCTION
real_t GravitySolver_multigrid::update_uniform_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition) 
{
  constexpr real_t f_L = 1.0;
  constexpr real_t f_C = -2.0;
  constexpr real_t f_R = 1.0;

  real_t neighbors(0.), stencil_diag_coeff(0.);
  for ( ComponentIndex3D dir : {IX,IY,IZ} )
  {
    CellIndex::offset_t offset = {}; offset[dir] = -1;
    const CellIndex iCell_L = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
    offset[dir] = 1;
    const CellIndex iCell_R = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
    DYABLO_ASSERT_KOKKOS_DEBUG( iCell_L.level_diff() >= 0, "Cannot have smaller neighbor" );
    DYABLO_ASSERT_KOKKOS_DEBUG( iCell_R.level_diff() >= 0, "Cannot have smaller neighbor" );
    real_t phi_L = get_field_value(U, Uintermediate, iCell_L, Isolution);
    real_t phi_R = get_field_value(U, Uintermediate, iCell_R, Isolution);
    if ( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0;
    if ( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0;
    neighbors += (f_L*phi_L + f_R*phi_R) / (size[dir] * size[dir]);
    stencil_diag_coeff += f_C / (size[dir] * size[dir]);
  }

  const real_t rhs = get_field_value(U, Uintermediate, iCell, Irhs);
  return (rhs - neighbors) / stencil_diag_coeff;
}

template <typename Array_t>
KOKKOS_INLINE_FUNCTION
real_t GravitySolver_multigrid::update_leaves_amr_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition) 
{
  constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};

  real_t neighbors(0.), stencil_diag_coeff(0.);
  for ( ComponentIndex3D dir : {IX,IY,IZ} )
  {
    CellIndex::offset_t offset = {}; offset[dir] = -1;
    const CellIndex iCell_L = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
    offset[dir] = 1;
    const CellIndex iCell_R = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
    DYABLO_ASSERT_KOKKOS_DEBUG( iCell_L.level_diff() >= 0, "Cannot have smaller neighbor" );
    DYABLO_ASSERT_KOKKOS_DEBUG( iCell_R.level_diff() >= 0, "Cannot have smaller neighbor" );
    real_t phi_L(0), phi_R(0.), f_L(0.), f_R(0.), f_C(0.);
    if (CellIndex::BIGGER == iCell_L.status)
    {
      phi_L = U.at(iCell, IP[dir]);
      phi_R = get_field_value(U, Uintermediate, iCell_R, Isolution);
      f_L = 8.0/3.0;
      f_C = -4.0;
      f_R = 4.0/3.0;
    }
    else if (CellIndex::BIGGER == iCell_R.status)
    {
      phi_L = get_field_value(U, Uintermediate, iCell_L, Isolution);
      phi_R = U.at(iCell, IP[dir]);
      f_L = 4.0/3.0;
      f_C = -4.0;
      f_R = 8.0/3.0;
    }
    else
    {
      phi_L = get_field_value(U, Uintermediate, iCell_L, Isolution);
      phi_R = get_field_value(U, Uintermediate, iCell_R, Isolution);
      f_L = 1.0;
      f_C = -2.0;
      f_R = 1.0;
    }
    if ( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0;
    if ( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0;
    neighbors += (f_L*phi_L + f_R*phi_R) / (size[dir] * size[dir]);
    stencil_diag_coeff += f_C / (size[dir] * size[dir]);
  }
  const real_t rhs = U.at(iCell, Irhs);
  return (rhs - neighbors) / stencil_diag_coeff;
}

template <typename Array_t>
KOKKOS_INLINE_FUNCTION
real_t GravitySolver_multigrid::update_intermediate_amr_correction_kernel(const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask) 
{
  real_t neighbors(0.), stencil_diag_coeff(0.);
  for ( ComponentIndex3D dir : {IX,IY,IZ} )
  {
    real_t a(1.0), b(1.0), phi_L(0.), phi_R(0.), f_L(0.), f_R(0.), f_C(0.);
    CellIndex::offset_t offset = {}; offset[dir] = -1;
    const CellIndex iCell_L = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
    offset[dir] = 1;
    const CellIndex iCell_R = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
    if (!iCell_L.iOct.isIntermediate)
    {
      f_L = 8.0/3.0;
      f_C = -4.0;
      f_R = 4.0/3.0;
      phi_L = 0.0;
      phi_R = Uintermediate.at(iCell_R, Isolution);
    }
    else if (!iCell_R.iOct.isIntermediate)
    {
      f_L = 4.0/3.0;
      f_C = -4.0;
      f_R = 8.0/3.0;
      phi_L = Uintermediate.at(iCell_L, Isolution);
      phi_R = 0.0;
    }
    else
    {
      const real_t neighbor_mask_L = Uintermediate.at(iCell_L, Imask);
      const real_t neighbor_mask_R = Uintermediate.at(iCell_R, Imask);
      if (neighbor_mask_L <= 0.) 
      {
        a = mask / (mask - neighbor_mask_L);
        phi_L = 0.0;
      } //else if (neighbor_mask_L < 1) a = 1;  // First-order reconstruction 
      else 
      {
        a = 1.0;
        phi_L = Uintermediate.at(iCell_L, Isolution);
      }
      if (neighbor_mask_R <= 0.) 
      {
        b = mask / (mask - neighbor_mask_R);
        phi_R = 0.0;
      } //else if (neighbor_mask_R < 1) b = 1;  // First-order reconstruction 
      else 
      {
        b = 1.0;
        phi_R = Uintermediate.at(iCell_R, Isolution);
      }
      f_L = 2.0 / (a * (a + b));
      f_R = 2.0 / (b * (a + b));
      f_C = -2.0 / (a * b);
    }
    if (boundarycondition[dir] == BC_ABSORBING && iCell_L.is_boundary()) phi_L = 0.;
    if (boundarycondition[dir] == BC_ABSORBING && iCell_R.is_boundary()) phi_R = 0.;

    neighbors += (f_L*phi_L + f_R*phi_R) / (size[dir] * size[dir]);
    stencil_diag_coeff += f_C / (size[dir] * size[dir]);
  }
  const real_t rhs = Uintermediate.at(iCell, Irhs);
  return (rhs - neighbors) / stencil_diag_coeff;
}
/**
 * @brief Compute the uniform operator (discrete Laplacian) on solution fields at a given level.
 * 
 * Applies a discrete Laplacian operator to the solution fields on both leaf and intermediate cells
 * at the specified grid level. The Laplacian is computed using uniform grid spacing and considers
 * boundary conditions.
 * 
 * The residual of the Laplacian operation is stored in the corresponding residual fields.
 * 
 * @param[in] level The multigrid level at which to apply the operator.
 * 
 * @note
 * - This function reads from the solution fields `pdata->U` and `pdata->Uintermediate`.
 * - The residual results are written to the fields `Iresidual` in both `pdata->U` (leaves) and
 *   `pdata->Uintermediate` (intermediate cells).
 */
void GravitySolver_multigrid::operator_uniform(const level_t level) 
{
  auto& U = pdata->U;
  auto& Uintermediate = pdata->Uintermediate;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const auto iter_space = Uintermediate.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool nonGhosts = false;
  constexpr bool Leaves = false;
  constexpr bool Intermediates = true;

  const auto octs = get_subview_octs<Target::LEAVES>(level);
  foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Operator", iter_space, octs,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    const real_t operator_value = operator_uniform_kernel(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
    U.at(iCell, Iresidual) = operator_value;
  });
  const auto octs_intermediate = get_subview_octs<Target::INTERMEDIATES>(level);
  foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Operator", iter_space, octs_intermediate,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    const real_t operator_value = operator_uniform_kernel(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
    Uintermediate.at(iCell, Iresidual) = operator_value;
  });
}

/**
 * @brief Residual on a uniform grid.
 * 
 * Computes the residual of a Poisson equation on a uniform grid.
 * 
 * @tparam target The target grid cells to operate on (LEAVES, INTERMEDIATES, or BOTH).
 * 
 * @param[in] level The grid level.
 * @param[in] U The data array to read solution and RHS values from (leaf cells).
 * @param[in] Uintermediate The data array to read solution and RHS values from (intermediate cells).
 * @param[in] boundarycondition Array of boundary condition types for each spatial direction.
 */
template <Target target> 
void GravitySolver_multigrid::residual_uniform(const level_t level) 
{
  if constexpr (target > Target::BOTH)
    static_assert(target <= Target::BOTH, "Residual uniform can only support LEAVES, INTERMEDIATES or BOTH targets");

  auto& U = pdata->U;
  auto& Uintermediate = pdata->Uintermediate;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const auto iter_space = Uintermediate.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool nonGhosts = false;
  constexpr bool Leaves = false;
  constexpr bool Intermediates = true;

  if constexpr (target == Target::LEAVES || target == Target::BOTH) 
  {
    const auto octs = get_subview_octs<Target::LEAVES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Residual", iter_space,  octs,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_uniform_kernel(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
      U.at(iCell, Iresidual) = U.at(iCell, Irhs) - operator_value;
    });
  }
  if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH) 
  {
    const auto octs_intermediate = get_subview_octs<Target::INTERMEDIATES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Residual", iter_space, octs_intermediate,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_uniform_kernel(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
      Uintermediate.at(iCell, Iresidual) = Uintermediate.at(iCell, Irhs) - operator_value;
    });
  }
}

/**
 * @brief Apply intermediate AMR correction for Laplacian operator at a given grid level.
 * 
 * Computes the Laplacian operator for intermediate AMR cells.
 * 
 * @param[in] level The grid level on which to apply the correction.
 */
void GravitySolver_multigrid::operator_intermediate_amr_correction(const level_t level) 
{
  auto& Uintermediate = pdata->Uintermediate;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const auto iter_space = Uintermediate.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool nonGhosts = false;
  constexpr bool Intermediates = true;

  const auto octs_intermediate = get_subview_octs<Target::INTERMEDIATES>(level);
  foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Residual", iter_space, octs_intermediate,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    const real_t mask = Uintermediate.at(iCell, Imask);
    if (mask <= 0.) return;

    const real_t operator_value = operator_intermediate_amr_correction_kernel(Uintermediate, level, iCell, size, iter_space, boundarycondition, mask);
    Uintermediate.at(iCell, Iresidual) = operator_value;
  });
}

/**
 * @brief Compute residual for intermediate cells with AMR on correction levels, at a given grid level.
 * 
 * Calculates the residual correction for intermediate cells considering adaptive mesh refinement effects.
 * 
 * @param[in] level The grid level on which to compute the residual.
 */
void GravitySolver_multigrid::residual_intermediate_amr_correction(const level_t level) 
{
  auto& Uintermediate = pdata->Uintermediate;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const auto iter_space = Uintermediate.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool nonGhosts = false;
  constexpr bool Intermediates = true;

  const auto octs_intermediate = get_subview_octs<Target::INTERMEDIATES>(level);
  foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Residual", iter_space, octs_intermediate,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    const real_t mask = Uintermediate.at(iCell, Imask);
    if (mask <= 0.0) return;

    const real_t operator_value = operator_intermediate_amr_correction_kernel(Uintermediate, level, iCell, size, iter_space, boundarycondition, mask);
    Uintermediate.at(iCell, Iresidual) = Uintermediate.at(iCell, Irhs) - operator_value;
  });
}

/**
 * @brief Compute the Laplacian operator on the finest AMR level.
 * 
 * This function computes the Laplacian operator (Poisson equation) using the multigrid method
 * at the finest adaptive mesh refinement (AMR) level. It processes both leaf cells and
 * intermediate cells, applying appropriate neighbor contributions and boundary conditions.
 * 
 * The result is stored in the residual data arrays for later use in the solver.
 * 
 * @param[in] level The AMR level to operate on.
 */
void GravitySolver_multigrid::operator_amr_finest(const level_t level) 
{
  auto& U = pdata->U;
  auto& Uintermediate = pdata->Uintermediate;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const auto iter_space = Uintermediate.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool nonGhosts = false;
  constexpr bool Leaves = false;
  constexpr bool Intermediates = true;

  const auto octs = get_subview_octs<Target::LEAVES>(level);
  foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Residual", iter_space, octs,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    const real_t operator_value = operator_leaves_amr_kernel(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
    U.at(iCell, Iresidual) = operator_value;
  });
  const auto octs_intermediate = get_subview_octs<Target::INTERMEDIATES>(level);
  foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Residual", iter_space, octs_intermediate,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    const real_t operator_value = operator_uniform_kernel(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
    Uintermediate.at(iCell, Iresidual) = operator_value;
  });
}

/**
 * @brief Compute the residual on the finest AMR level.
 * 
 * Calculates the residual of the Poisson equation on the finest adaptive mesh refinement (AMR) level.
 * 
 * @param[in] level The AMR level to compute the residual for.
 */
void GravitySolver_multigrid::residual_amr_finest(const level_t level) 
{
  auto& U = pdata->U;
  auto& Uintermediate = pdata->Uintermediate;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const auto iter_space = Uintermediate.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool nonGhosts = false;
  constexpr bool Leaves = false;
  constexpr bool Intermediates = true;

  const auto octs = get_subview_octs<Target::LEAVES>(level);
  foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Residual", iter_space, octs,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    const real_t operator_value = operator_leaves_amr_kernel(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
    U.at(iCell, Iresidual) = U.at(iCell, Irhs) - operator_value;
  });
  const auto octs_intermediate = get_subview_octs<Target::INTERMEDIATES>(level);
  foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Residual", iter_space, octs_intermediate,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    const real_t operator_value = operator_uniform_kernel(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
    Uintermediate.at(iCell, Iresidual) = Uintermediate.at(iCell, Irhs) - operator_value;
  });
}

/**
 * @brief Perform a Gauss-Seidel relaxation sweep on intermediate cells at a given AMR level.
 * 
 * Updates the solution on intermediate cells of the adaptive mesh refinement (AMR) hierarchy
 * by performing a Gauss-Seidel sweep. The update uses neighboring cell contributions weighted
 * appropriately for AMR corrections, considering boundary conditions and mask values.
 * 
 * @tparam Array_t Type of the data array.
 * 
 * @param[in,out] Uintermediate The data array holding intermediate solution, residuals, masks, and RHS.
 * @param[in] level Multigrid level.
 * @param[in] iCell The cell index identifying the current cell being updated.
 * @param[in] size The physical cell size in each spatial direction for the current AMR level.
 * @param[in] boundarycondition Array specifying the boundary conditions for each spatial direction.
 */
template< typename Array_t > 
KOKKOS_INLINE_FUNCTION
void GravitySolver_multigrid::gauss_seidel_intermediate_amr_correction(Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition) 
{
  constexpr real_t w_relax(1.25);
  const real_t mask = Uintermediate.at(iCell, Imask);
  if (mask <= 0.) return;
  
  const auto iter_space = Uintermediate.getShape();
  const real_t solution_update = update_intermediate_amr_correction_kernel(Uintermediate, level, iCell, size, iter_space, boundarycondition, mask);
  const real_t solution_old = Uintermediate.at(iCell, Isolution);
  Uintermediate.at(iCell, Isolution) += w_relax * ( solution_update - solution_old);
}

/**
 * @brief Perform a Gauss-Seidel relaxation sweep on leaf cells at the finest AMR level.
 * 
 * Updates the solution (e.g., gravitational potential) on leaf cells of the adaptive mesh refinement (AMR)
 * hierarchy at the finest level using a Gauss-Seidel sweep. The update accounts for neighboring cell values,
 * boundary conditions, and relaxation weighting.
 * 
 * @tparam Array_t Type of the array containing solution and auxiliary data.
 * 
 * @param[in,out] U The array holding solution, residuals, right-hand side, and related data on leaf cells.
 * @param[in] Uintermediate The array holding intermediate-level data.
 * @param[in] level Multigrid level.
 * @param[in] iCell The cell index identifying the current leaf cell being updated.
 * @param[in] size The physical cell size in each spatial direction at the current AMR level.
 * @param[in] boundarycondition Array specifying the boundary conditions for each spatial direction.
 */
template< typename Array_t >
KOKKOS_INLINE_FUNCTION
void GravitySolver_multigrid::gauss_seidel_leaves_amr_finest(Array_t& U, Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition) 
{
  const auto iter_space = Uintermediate.getShape();
  constexpr real_t w_relax(1.25);

  const real_t solution_update = update_leaves_amr_kernel(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
  const real_t solution_old = U.at(iCell, Isolution);
  U.at(iCell, Isolution) += w_relax * ( solution_update - solution_old);
}

/**
 * @brief Perform a Gauss-Seidel relaxation sweep on leaf cells on a uniform grid.
 * 
 * Applies a Gauss-Seidel update to the solution on leaf cells assuming a uniform grid spacing.
 * This function computes the Laplacian contribution from neighboring cells and updates the
 * solution with a relaxation factor.
 * 
 * @tparam Array_t Type of the array holding solution and related data.
 * 
 * @param[in,out] U The array containing the solution, right-hand side, and residual data for leaf cells.
 * @param[in] Uintermediate The array with intermediate data for corrections or coupling.
 * @param[in] level Multigrid level.
 * @param[in] iCell The index of the current leaf cell being updated.
 * @param[in] size The cell size in each spatial direction (uniform grid spacing).
 * @param[in] boundarycondition Boundary conditions applied in each spatial direction.
 */
template< typename Array_t > 
KOKKOS_INLINE_FUNCTION
void GravitySolver_multigrid::gauss_seidel_leaves_uniform(Array_t& U, Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition) 
{
  const auto iter_space = Uintermediate.getShape();
  constexpr real_t w_relax(1.25);
  const real_t solution_update = update_uniform_kernel(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
  const real_t solution_old = U.at(iCell, Isolution);
  U.at(iCell, Isolution) += w_relax * ( solution_update - solution_old);
}

/**
 * @brief Perform a Gauss-Seidel relaxation sweep on intermediate cells on a uniform grid.
 * 
 * Updates the solution on intermediate cells using Gauss-Seidel iteration with uniform grid spacing.
 * The function computes contributions from neighboring cells and applies a relaxation factor.
 * 
 * @tparam Array_t Type of the array holding solution and related data.
 * 
 * @param[in] U The primary data array (read-only here).
 * @param[in,out] Uintermediate The array containing intermediate-level data.
 * @param[in] level Multigrid level.
 * @param[in] iCell The index of the current intermediate cell being updated.
 * @param[in] size The cell size in each spatial direction (uniform grid spacing).
 * @param[in] boundarycondition Boundary conditions applied in each spatial direction.
 */
template< typename Array_t >
KOKKOS_INLINE_FUNCTION
void GravitySolver_multigrid::gauss_seidel_intermediate(Array_t& U, Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition) 
{
  const auto iter_space = Uintermediate.getShape();
  constexpr real_t w_relax(1.25);
  const real_t solution_update = update_uniform_kernel(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
  const real_t solution_old = Uintermediate.at(iCell, Isolution);
  Uintermediate.at(iCell, Isolution) += w_relax * ( solution_update - solution_old );
}

/**
 * @brief Perform a Gauss-Seidel sweep on intermediate cells at a given AMR level using red-black ordering.
 * 
 * Applies the Gauss-Seidel relaxation on the intermediate correction cells of an AMR grid level.
 * The function executes either on red or black cells depending on the template parameter.
 * This red-black ordering helps with parallelism and convergence in iterative solvers.
 * 
 * @tparam is_red Compile-time flag to select red (true) or black (false) cells.
 * 
 * @param[in] level The AMR grid level at which to perform the sweep.
 */
template<bool is_red>
void GravitySolver_multigrid::gauss_seidel_intermediate_amr_correction_rb(const level_t level) 
{
  auto& Uintermediate = pdata->Uintermediate;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const auto iter_space = Uintermediate.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool nonGhosts = false;
  constexpr bool Intermediates = true;
  
  auto apply_gauss_seidel = KOKKOS_LAMBDA(const CellIndex& iCell) 
  {
    gauss_seidel_intermediate_amr_correction(Uintermediate, level, iCell, size, boundarycondition);
  };

  const auto octs_intermediate = get_subview_octs<Target::INTERMEDIATES>(level);
  foreach_cell.foreach_gauss_seidel_cell_in_octants<is_red, nonGhosts, Intermediates>("Gauss-Seidel", iter_space, octs_intermediate, apply_gauss_seidel);
}

/**
 * @brief Perform a Gauss-Seidel sweep on leaf cells at the finest AMR level using red-black ordering.
 * 
 * Executes the Gauss-Seidel relaxation on leaf cells of the finest AMR grid level.
 * The sweep is performed either on red or black cells depending on the template parameter.
 * Red-black ordering improves parallelism and convergence in iterative solvers.
 * 
 * @tparam is_red Compile-time flag to select red (true) or black (false) cells.
 * 
 * @param[in] level The AMR grid level at which to perform the sweep.
 */
template< bool is_red >
void GravitySolver_multigrid::gauss_seidel_leaves_amr_finest_rb(const level_t level) 
{
  auto& U = pdata->U;
  const auto& Uintermediate = pdata->Uintermediate;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const auto iter_space = Uintermediate.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool nonGhost = false;
  constexpr bool Leaves = false;

  auto apply_gauss_seidel = KOKKOS_LAMBDA(const CellIndex& iCell) 
  {
    gauss_seidel_leaves_amr_finest(U, Uintermediate, level, iCell, size, boundarycondition);
  };

  const auto octs = get_subview_octs<Target::LEAVES>(level);
  foreach_cell.foreach_gauss_seidel_cell_in_octants<is_red, nonGhost, Leaves>("Gauss-Seidel", iter_space, octs, apply_gauss_seidel);
}

/**
 * @brief Perform a Gauss-Seidel sweep on leaf cells on a uniform grid with red-black ordering.
 * 
 * Executes the Gauss-Seidel relaxation on leaf cells of a uniform grid at a specified AMR level.
 * The sweep is done on either red or black cells based on the template parameter.
 * This red-black ordering enhances parallel efficiency and convergence properties.
 * 
 * @tparam is_red Compile-time boolean indicating whether to process red cells (true) or black cells (false).
 * 
 * @param[in] level The AMR grid level to perform the sweep on.
 */
template< bool is_red >
void GravitySolver_multigrid::gauss_seidel_leaves_uniform_rb(const level_t level) 
{
  auto& U = pdata->U;
  const auto& Uintermediate = pdata->Uintermediate;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const auto iter_space = Uintermediate.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool nonGhosts = false;
  constexpr bool Leaves = false;

  auto apply_gauss_seidel = KOKKOS_LAMBDA(const CellIndex& iCell) 
  {
    gauss_seidel_leaves_uniform(U, Uintermediate, level, iCell, size, boundarycondition);
  };

  const auto octs = get_subview_octs<Target::LEAVES>(level);
  foreach_cell.foreach_gauss_seidel_cell_in_octants<is_red, nonGhosts, Leaves>("Gauss-Seidel", iter_space, octs, apply_gauss_seidel);
}

/**
 * @brief Perform a Gauss-Seidel sweep on intermediate cells with red-black ordering.
 * 
 * Executes the Gauss-Seidel relaxation on intermediate cells at a specified AMR level.
 * The sweep is applied to either red or black intermediate cells depending on the template parameter.
 * This red-black coloring helps improve convergence and parallel performance.
 * 
 * @tparam is_red Compile-time boolean indicating whether to operate on red cells (true) or black cells (false).
 * 
 * @param[in] level The AMR grid level on which to perform the sweep.
 */
template< bool is_red >
void GravitySolver_multigrid::gauss_seidel_intermediate_rb(const level_t level) 
{
  const auto& U = pdata->U;
  auto& Uintermediate = pdata->Uintermediate;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const auto iter_space = Uintermediate.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool nonGhosts = false;
  constexpr bool Intermediates = true;

  auto apply_gauss_seidel = KOKKOS_LAMBDA(const CellIndex& iCell) 
  {
    gauss_seidel_intermediate(U, Uintermediate, level, iCell, size, boundarycondition);
  };

  const auto octs_intermediate = get_subview_octs<Target::INTERMEDIATES>(level);
  foreach_cell.foreach_gauss_seidel_cell_in_octants<is_red, nonGhosts, Intermediates>("Gauss-Seidel", iter_space, octs_intermediate, apply_gauss_seidel);
}

/**
 * @brief Perform multiple Gauss-Seidel smoothing iterations on intermediate cells at an AMR level.
 * 
 * Applies red-black Gauss-Seidel sweeps to correct the intermediate solution at the specified AMR level.
 * Supports distributed MPI execution by exchanging ghost cell data after each half sweep when required.
 * 
 * @param[in] U_ Reference to the user data containing solution arrays.
 * @param[in] nIterations Number of smoothing iterations to perform.
 * @param[in] level The AMR grid level to smooth.
 * @param[in] ghost_comm Ghost communicator used for MPI ghost data exchanges.
 */
void GravitySolver_multigrid::smoothing_intermediate_amr_correction(UserData& U_, const uint32_t nIterations, const level_t level, const GhostCommunicator& ghost_comm_minimal) 
{
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isMPILevel = isDistributed && (level >= pdata->first_mpi_multigrid_level);
  constexpr bool is_red = true;
  constexpr bool is_black = false;
  for (uint32_t i(0u); i < nIterations; i++) 
  {
    gauss_seidel_intermediate_amr_correction_rb<is_red>(level);
    if (isMPILevel) exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"solution"}, ghost_comm_minimal);

    gauss_seidel_intermediate_amr_correction_rb<is_black>(level);
    if (isMPILevel && i < nIterations - 1u) exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"solution"}, ghost_comm_minimal);
  }
}

/**
 * @brief Perform Gauss-Seidel smoothing on uniform grid cells at a specified AMR level.
 * 
 * This function applies red-black Gauss-Seidel sweeps to either leaf cells, intermediate cells, 
 * or both on a uniform grid at the given level. Supports distributed MPI execution with ghost 
 * data exchanges after each sweep where necessary.
 * 
 * @tparam target Specifies the target cells to smooth: LEAVES, INTERMEDIATES, or BOTH.
 * @param[in] U_ Reference to user data containing solution arrays.
 * @param[in] nIterations Number of smoothing iterations to perform.
 * @param[in] level The AMR grid level to smooth.
 * @param[in] ghost_comm Ghost communicator for MPI ghost data exchange.
 */
template <Target target>
void GravitySolver_multigrid::smoothing_uniform(UserData& U_, const uint32_t nIterations, const level_t level, const GhostCommunicator& ghost_comm_minimal) 
{
  if constexpr (target > Target::BOTH)
    static_assert(target <= Target::BOTH, "Smoothing uniform can only support LEAVES, INTERMEDIATES or BOTH targets");  
  
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isMPILevel = isDistributed && (level >= pdata->first_mpi_multigrid_level);
  constexpr bool is_red = true;
  constexpr bool is_black = false;
  for (uint32_t i(0u); i < nIterations; i++) 
  {
    if constexpr (target == Target::LEAVES || target == Target::BOTH)
      gauss_seidel_leaves_uniform_rb<is_red>(level);
    if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH)
      gauss_seidel_intermediate_rb<is_red>(level);

    if (isMPILevel) exchange_ghosts_at_level<target>(U_, level, {"solution"}, ghost_comm_minimal);

    if constexpr (target == Target::LEAVES || target == Target::BOTH)
      gauss_seidel_leaves_uniform_rb<is_black>(level);
    if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH)
      gauss_seidel_intermediate_rb<is_black>(level);

    if (isMPILevel && i < nIterations - 1u) exchange_ghosts_at_level<target>(U_, level, {"solution"}, ghost_comm_minimal);
  }
}

/**
 * @brief Perform Gauss-Seidel smoothing on leaf and intermediate cells at the finest AMR level.
 * 
 * Applies red-black Gauss-Seidel sweeps on leaf cells (finest AMR level) and intermediate cells.
 * Supports distributed MPI execution by exchanging ghost cell data after sweeps as needed.
 * 
 * @param[in] U_ Reference to user data containing solution arrays.
 * @param[in] nIterations Number of smoothing iterations to perform.
 * @param[in] level The AMR grid level to smooth.
 * @param[in] ghost_comm Ghost communicator for MPI ghost data exchange.
 */
void GravitySolver_multigrid::smoothing_amr_finest(UserData& U_, const uint32_t nIterations, const level_t level, const GhostCommunicator& ghost_comm_minimal) 
{
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isMPILevel = isDistributed && (level >= pdata->first_mpi_multigrid_level);
  constexpr bool is_red = true;
  constexpr bool is_black = false;
  for (uint32_t i(0u); i < nIterations; i++) 
  {
    gauss_seidel_leaves_amr_finest_rb<is_red>(level);
    gauss_seidel_intermediate_rb<is_red>(level);

    if (isMPILevel) exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comm_minimal);

    gauss_seidel_leaves_amr_finest_rb<is_black>(level);
    gauss_seidel_intermediate_rb<is_black>(level);

    if (isMPILevel && i < nIterations - 1u) exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comm_minimal);
  }
}

/**
 * @brief Count number of octs before a given level.
 * 
 * Computes the total number of octs before a given level.
 * Example values:
 * - nbOcts_before_level(0) = 0
 * - nbOcts_before_level(1) = 1
 * - nbOcts_before_level(2) = 9
 * 
 * @param[in] level The level for which to count the octs before it.
 * @return uint32_t The total number of octs before the specified level.
 */
KOKKOS_INLINE_FUNCTION
uint32_t nbOcts_before_level(const uint32_t level)
{
  return ((1u << (3u*level)) - 1u) / 7u;
}

/**
 * @brief Right hand term of the Poisson equation in the non-cosmological case.
 * 
 * The right hand side of the Poisson equation for gravity in the non-cosmological case
 * is 4 * pi * G * rho.
 * 
 * @param[in] Uin Array to read the density from.
 * @param[in] iCell_Uin Cell index where to read the density.
 * @param[in] rho_mean Average value of rho in the box for periodic cases.
 * @param[in] four_Pi_G Value of 4 * pi * G.
 * @return real_t The right-hand side term value at the given cell.
 */
KOKKOS_INLINE_FUNCTION
real_t GravitySolver_multigrid::b(const UserData::FieldAccessor& Uin, const CellIndex& iCell_Uin, real_t rho_mean, real_t four_Pi_G)
{
  return four_Pi_G*(Uin.at(iCell_Uin, Irho)-rho_mean);
}

real_t GravitySolver_multigrid::MPI_Allreduce_scalar( real_t local_v )
{
  real_t res;
  MPI_Allreduce( &local_v, &res, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
  return res;
}

uint32_t GravitySolver_multigrid::MPI_Allreduce_int_max( uint32_t local_v )
{
  uint32_t res;
  MPI_Allreduce( &local_v, &res, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD );
  return res;
}

/**
 * @brief Reduce data on non-MPI multigrid levels by performing MPI_Allreduce sums.
 * 
 * This function performs a reduction operation on data fields over non-MPI multigrid levels,
 * combining data across processes where applicable.
 * 
 * @tparam T Type of elements in the field array.
 * @tparam N Number of fields to reduce.
 * @param[in] first_nonMPI_multigrid_level The first multigrid level without MPI distribution.
 * @param[in] iFields Array of field indices to be reduced.
 */
template< typename T, size_t N >
void GravitySolver_multigrid::reduce_nonMPI_levels(const level_t first_nonMPI_multigrid_level, const Kokkos::Array<T, N>& iFields) 
{
  constexpr uint32_t num_vars = N; // number of vars for each cell

  auto& Uintermediate = pdata->Uintermediate;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const auto iter_space = Uintermediate.getShape();
  const uint32_t bx=iter_space.bx, by=iter_space.by, bz=iter_space.bz ;
  const uint32_t nbCellsPerBlock = bx * by * bz;
  const uint32_t ncells_1d = 1u << first_nonMPI_multigrid_level; // Total number of octants at level (first_mpi_multigrid_level - 1)
  const uint32_t nbOcts = ncells_1d*ncells_1d*ncells_1d;
  Kokkos::View<real_t*> deviceArray("deviceArray", nbOcts * nbCellsPerBlock * num_vars);

  Kokkos::parallel_for( "Reduce non-MPI levels", Kokkos::RangePolicy<>(0, nbOcts * nbCellsPerBlock * num_vars),
    KOKKOS_LAMBDA( const uint32_t index )
  {
    const uint32_t idx = index / num_vars;
    const uint32_t ivar = index % num_vars;
    const uint32_t iOct = idx / nbCellsPerBlock;
    const uint32_t iz = iOct/(ncells_1d*ncells_1d);
    const uint32_t iy = (iOct - iz*ncells_1d*ncells_1d)/ncells_1d;
    const uint32_t ix = iOct - iy*ncells_1d - iz*ncells_1d*ncells_1d;
    const auto iOct_cell = lmesh.getiOctIntermediateFromCoordinates(ix, iy, iz, first_nonMPI_multigrid_level);

    // Find cell indices
    const uint32_t index_local = idx%nbCellsPerBlock;
    const uint32_t k = index_local/(bx*by);
    const uint32_t j = (index_local - k*bx*by)/bx;
    const uint32_t i = index_local - j*bx - k*bx*by;

    // Finalise
    const CellIndex iCell {iOct_cell, i, j, k, bx, by, bz};
    deviceArray(index) = Uintermediate.at(iCell, iFields[ivar]);
  });

  #ifdef MPI_IS_CUDA_AWARE 
    Kokkos::fence();
    mpi_comm.MPI_Allreduce(deviceArray.data(), deviceArray.data(), nbOcts * nbCellsPerBlock * num_vars, MpiComm::MPI_Op_t::SUM);
    Kokkos::fence();
  #else
    auto hostArray = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), deviceArray);
    mpi_comm.MPI_Allreduce(hostArray.data(), hostArray.data(), nbOcts * nbCellsPerBlock * num_vars, MpiComm::MPI_Op_t::SUM);
    Kokkos::deep_copy(deviceArray, hostArray);
  #endif

  Kokkos::parallel_for( "Reduce non-MPI levels", Kokkos::RangePolicy<>(0, nbOcts * nbCellsPerBlock * num_vars),
    KOKKOS_LAMBDA( const uint32_t index )
  {
    const uint32_t idx = index / num_vars;
    const uint32_t ivar = index % num_vars;
    const uint32_t iOct = idx / nbCellsPerBlock;
    const uint32_t iz = iOct/(ncells_1d*ncells_1d);
    const uint32_t iy = (iOct - iz*ncells_1d*ncells_1d)/ncells_1d;
    const uint32_t ix = iOct - iy*ncells_1d - iz*ncells_1d*ncells_1d;
    auto iOct_cell = lmesh.getiOctIntermediateFromCoordinates(ix, iy, iz, first_nonMPI_multigrid_level);

    // Find cell indices
    const uint32_t index_local = idx%nbCellsPerBlock;
    const uint32_t k = index_local/(bx*by);
    const uint32_t j = (index_local - k*bx*by)/bx;
    const uint32_t i = index_local - j*bx - k*bx*by;

    // Finalise
    const CellIndex iCell {iOct_cell, i, j, k, bx,by,bz, CellIndex::LOCAL_TO_BLOCK};
    Uintermediate.at(iCell, iFields[ivar]) = deviceArray(index);
  });
}

/**
 * @brief Sort and count Leaf and Intermediate (+ ghosts) octants per AMR level.
 * 
 * This function sort and counts leaf and intermediate octants,
 * ghosts, and intermediate ghosts per level in the adaptive mesh refinement (AMR) mesh.
 * The counts are stored in pdata arrays for later use.
 * 
 * @param[in] lmesh The LightOctree object representing the AMR mesh.
 */
void GravitySolver_multigrid::sort_octants_per_level(const LightOctree& lmesh) 
{
  const level_t level_max = lmesh.get_level_max();
  const level_t nlevel = level_max + 1;
  // Count number of octs and ghosts in AMR per level
  const uint32_t numOcts = lmesh.getNumOctants();
  const uint32_t numIntermediateOcts = lmesh.getNumIntermediateOctants();
  const uint32_t numGhosts = lmesh.getNumGhosts();
  const uint32_t numIntermediateGhosts = lmesh.getNumIntermediateGhosts();


  Kokkos::View<uint32_t*> octs_per_level("octs_per_level", numOcts);
  Kokkos::View<uint32_t*> octs_intermediate_per_level("octs_intermediate_per_level", numIntermediateOcts);
  Kokkos::View<uint32_t*> ghosts_per_level("ghosts_per_level", numGhosts);
  Kokkos::View<uint32_t*> ghosts_intermediate_per_level("ghosts_intermediate_per_level", numIntermediateGhosts);

  uint32_t numOcts_tmp(0u), numIntermediateOcts_tmp(0u), numGhosts_tmp(0u), numIntermediateGhosts_tmp(0u);
  for (level_t ilevel = 0; ilevel < nlevel; ilevel++) 
  {
    uint32_t numOcts_local(0u), numIntermediateOcts_local(0u), numGhosts_local(0u), numIntermediateGhosts_local(0u);
    Kokkos::parallel_scan( "Count number of octs per level", Kokkos::RangePolicy<>(0, numOcts),
      KOKKOS_LAMBDA( const uint32_t iOct, uint32_t& ilist, bool final )
    {
      const level_t level = lmesh.getLevel({iOct, false, false});
      if (level == ilevel)
      {
        if (final) octs_per_level(ilist + numOcts_tmp) = iOct;
        ilist++;
      }
    }, numOcts_local);
    Kokkos::parallel_scan( "Count number of intermediate octs per level", Kokkos::RangePolicy<>(0, numIntermediateOcts),
      KOKKOS_LAMBDA( const uint32_t iOct, uint32_t& ilist, bool final )
    {
      const level_t level = lmesh.getLevel({iOct, false, true});
      if (level == ilevel)
      {
        if (final) octs_intermediate_per_level(ilist + numIntermediateOcts_tmp) = iOct;
        ilist++;
      }
    }, numIntermediateOcts_local);
    Kokkos::parallel_scan( "Count number of ghosts per level", Kokkos::RangePolicy<>(0, numGhosts),
      KOKKOS_LAMBDA( const uint32_t iOct, uint32_t& ilist, bool final )
    {
      const level_t level = lmesh.getLevel({iOct, true, false});
      if (level == ilevel)
      {
        if (final) ghosts_per_level(ilist + numGhosts_tmp) = iOct;
        ilist++;
      }
    }, numGhosts_local);
    Kokkos::parallel_scan( "Count number of intermediate ghosts per level", Kokkos::RangePolicy<>(0, numIntermediateGhosts),
      KOKKOS_LAMBDA( const uint32_t iOct, uint32_t& ilist, bool final )
    {
      const level_t level = lmesh.getLevel({iOct, true, true});
      if (level == ilevel)
      {
        if (final) ghosts_intermediate_per_level(ilist + numIntermediateGhosts_tmp) = iOct;
        ilist++;
      }
    }, numIntermediateGhosts_local);
    numOcts_tmp += numOcts_local;
    numIntermediateOcts_tmp += numIntermediateOcts_local;
    numGhosts_tmp += numGhosts_local;
    numIntermediateGhosts_tmp += numIntermediateGhosts_local;
  }
  DYABLO_ASSERT_KOKKOS_DEBUG( numOcts_tmp == numOcts, "Number of octants per level is not correct");
  DYABLO_ASSERT_KOKKOS_DEBUG( numIntermediateOcts_tmp == numIntermediateOcts, "Number of intermediate octants per level is not correct");
  DYABLO_ASSERT_KOKKOS_DEBUG( numGhosts_tmp == numGhosts, "Number of ghosts per level is not correct");
  DYABLO_ASSERT_KOKKOS_DEBUG( numIntermediateGhosts_tmp == numIntermediateGhosts, "Number of intermediate ghosts per level is not correct");
  pdata->octs_per_level = octs_per_level;
  pdata->octs_intermediate_per_level = octs_intermediate_per_level;
  pdata->ghosts_per_level = ghosts_per_level;
  pdata->ghosts_intermediate_per_level = ghosts_intermediate_per_level;
}

/**
 * @brief Count the number of Leaf and Intermediate (+ ghosts) octants per AMR level.
 * 
 * This function counts how many octants (leaf, intermediate, ghosts, intermediate ghosts)
 * exist per level in the adaptive mesh refinement (AMR) mesh. It uses Kokkos parallel
 * operations to perform atomic increments of counters per level and prints out the counts.
 * 
 * @param[in] lmesh The LightOctree object representing the AMR mesh.
 */
void GravitySolver_multigrid::count_octants_per_level(const LightOctree& lmesh) 
// Count number of Leaf and Intermediate (+ ghosts) octs in AMR
{
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const int mpi_rank = foreach_cell.get_amr_mesh().getRank(); 
  const level_t level_max = lmesh.get_level_max();
  const level_t nlevels = level_max + 1;
  Kokkos::View<uint32_t*> octs_per_level_count("octs_per_level", nlevels+1);
  Kokkos::View<uint32_t*> octs_intermediate_per_level_count("octs_intermediate_per_level", nlevels+1);
  Kokkos::View<uint32_t*> ghosts_per_level_count("ghosts_per_level", nlevels+1);
  Kokkos::View<uint32_t*> ghosts_intermediate_per_level_count("ghosts_intermediate_per_level", nlevels+1);
  Kokkos::deep_copy(octs_per_level_count, 0);
  Kokkos::deep_copy(octs_intermediate_per_level_count, 0);
  Kokkos::deep_copy(ghosts_per_level_count, 0);
  Kokkos::deep_copy(ghosts_intermediate_per_level_count, 0);


  // Count number of octs and ghosts in AMR per level
  const int numOcts = lmesh.getNumOctants();
  const int numIntermediateOcts = lmesh.getNumIntermediateOctants();
  const int numGhosts = lmesh.getNumGhosts();
  const int numIntermediateGhosts = lmesh.getNumIntermediateGhosts();
  Kokkos::parallel_for( "Count number of octs per level", Kokkos::RangePolicy<>(0, numOcts),
    KOKKOS_LAMBDA( const uint32_t iOct )
  {
    const level_t level = lmesh.getLevel({iOct, false, false});
    Kokkos::atomic_add( &octs_per_level_count(level), 1 );
  }
  );
  Kokkos::parallel_for( "Count number of intermediate octs per level", Kokkos::RangePolicy<>(0, numIntermediateOcts),
    KOKKOS_LAMBDA( const uint32_t iOct )
  {
    const level_t level = lmesh.getLevel({iOct, false, true});
    Kokkos::atomic_add( &octs_intermediate_per_level_count(level), 1 );
  }
  );
  Kokkos::parallel_for( "Count number of ghosts per level", Kokkos::RangePolicy<>(0, numGhosts),
    KOKKOS_LAMBDA( const uint32_t iOct )
  {
    const level_t level = lmesh.getLevel({iOct, true, false});
    Kokkos::atomic_add( &ghosts_per_level_count(level), 1 );
  }
  );
  Kokkos::parallel_for( "Count number of intermediate ghosts per level", Kokkos::RangePolicy<>(0, numIntermediateGhosts),
    KOKKOS_LAMBDA( const uint32_t iOct )
  {
    const level_t level = lmesh.getLevel({iOct, true, true});
    Kokkos::atomic_add( &ghosts_intermediate_per_level_count(level), 1 );
  }
  );

  const auto octs_per_level_count_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), octs_per_level_count);
  const auto octs_intermediate_per_level_count_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), octs_intermediate_per_level_count);
  const auto ghosts_per_level_count_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ghosts_per_level_count);
  const auto ghosts_intermediate_per_level_count_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ghosts_intermediate_per_level_count);


  for(level_t ilevel(0); ilevel <= level_max; ilevel++)
  { 
    const uint32_t octs = octs_per_level_count_host(ilevel);
    const uint32_t ghosts = ghosts_per_level_count_host(ilevel);
    const uint32_t octs_intermediate = octs_intermediate_per_level_count_host(ilevel);
    const uint32_t ghosts_intermediate = ghosts_intermediate_per_level_count_host(ilevel);
    [[maybe_unused]] const real_t mean_total_nbOctants_per_dimension = Kokkos::floor(Kokkos::cbrt(octs+ghosts+octs_intermediate+ghosts_intermediate));
    [[maybe_unused]] const real_t total_nbOctants_per_dimension = (1U << ilevel);
    DYABLO_ASSERT_KOKKOS_DEBUG( mean_total_nbOctants_per_dimension <= total_nbOctants_per_dimension, "Cannot count more octants per level than there are in the simulation" );
    printf("Rank %d Octree Level %d, octs %u (+ %u) intermediate %u (+ %u)\n", mpi_rank, ilevel, octs, ghosts, octs_intermediate, ghosts_intermediate);
  }

  // Now accumulate
  uint32_t total = 0u;
  Kokkos::parallel_scan("Accumulate", Kokkos::RangePolicy<>(0, nlevels + 1) ,
    KOKKOS_LAMBDA (const uint32_t i ,uint32_t& update , bool final ) 
  {
    const uint32_t val = octs_per_level_count(i);
    if (final)
      octs_per_level_count(i) = update ;
    update += val;
  }, total);
  Kokkos::parallel_scan("Accumulate", Kokkos::RangePolicy<>(0, nlevels + 1) ,
    KOKKOS_LAMBDA (const uint32_t i ,uint32_t& update , bool final ) 
  {
    const uint32_t val = octs_intermediate_per_level_count(i);
    if (final)
      octs_intermediate_per_level_count(i) = update ;
    update += val;
  }, total);
  Kokkos::parallel_scan("Accumulate", Kokkos::RangePolicy<>(0, nlevels + 1) ,
    KOKKOS_LAMBDA (const uint32_t i ,uint32_t& update , bool final ) 
  {
    const uint32_t val = ghosts_per_level_count(i);
    if (final)
      ghosts_per_level_count(i) = update ;
    update += val;
  }, total);
  Kokkos::parallel_scan("Accumulate", Kokkos::RangePolicy<>(0, nlevels + 1) ,
    KOKKOS_LAMBDA (const uint32_t i ,uint32_t& update , bool final ) 
  {
    const uint32_t val = ghosts_intermediate_per_level_count(i);
    if (final)
      ghosts_intermediate_per_level_count(i) = update ;
    update += val;
  }, total);

  pdata->octs_per_level_count = octs_per_level_count;
  pdata->octs_intermediate_per_level_count = octs_intermediate_per_level_count;
  pdata->ghosts_per_level_count = ghosts_per_level_count;
  pdata->ghosts_intermediate_per_level_count = ghosts_intermediate_per_level_count;

  /* for(level_t ilevel = 0; ilevel <= level_max; ilevel++)
  { 
    const uint32_t octs = octs_per_level_count_host(ilevel);
    const uint32_t ghosts = ghosts_per_level_count_host(ilevel);
    const uint32_t octs_intermediate = octs_intermediate_per_level_count_host(ilevel);
    const uint32_t ghosts_intermediate = ghosts_intermediate_per_level_count_host(ilevel);
    printf("Accumulated, Rank %d Octree Level %d, octs %u (+ %u) intermediate %u (+ %u)\n", mpi_rank, ilevel, octs, ghosts, octs_intermediate, ghosts_intermediate);
  } */
}

template <Target target> 
const Kokkos::View<uint32_t*> GravitySolver_multigrid::get_subview_octs(const level_t level) const
{return get_subview_octs<target>(level, level);}

template <Target target> 
const Kokkos::View<uint32_t*> GravitySolver_multigrid::get_subview_octs(const level_t level_min, const level_t level_max) const
{
  if constexpr (target == Target::BOTH || target == Target::BOTH_GHOSTS || target == Target::ALL || target == Target::ALL_LEAVES || target == Target::ALL_INTERMEDIATES)
  {
    static_assert(target < Target::BOTH, "Can only select a subiew of one specific target.");
  }

  const auto make_subview = [](const auto& view, const auto& count, const level_t level_min, const level_t level_max) {
    DYABLO_ASSERT_KOKKOS_DEBUG( level_min < count.size(), "Level out of bounds in octs_per_level_count" );
    const auto count_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), count);
    return Kokkos::subview(view, std::make_pair(count_host(level_min), count_host(level_max + 1)));
  };

  if constexpr (target == Target::LEAVES)
  {
    return make_subview(pdata->octs_per_level, pdata->octs_per_level_count, level_min, level_max);
  }
  if constexpr (target == Target::INTERMEDIATES)
  {
    return make_subview(pdata->octs_intermediate_per_level, pdata->octs_intermediate_per_level_count, level_min, level_max);
  }
  if constexpr (target == Target::GHOST_LEAVES)
  {
    return make_subview(pdata->ghosts_per_level, pdata->ghosts_per_level_count, level_min, level_max);
  }
  if constexpr (target == Target::GHOST_INTERMEDIATES)
  {
    return make_subview(pdata->ghosts_intermediate_per_level, pdata->ghosts_intermediate_per_level_count, level_min, level_max);
  }
}

//} // namespace
template <Target target, class GhostComm >
void GravitySolver_multigrid::exchange_ghosts_at_level(UserData& U_, const level_t level, const std::vector< std::string >& exchange_vars, GhostComm& ghost_comm)
{
  std::vector<UserData::FieldAccessor::FieldInfo> field_info;
  for(uint8_t i(0); i < exchange_vars.size(); i++)
    field_info.push_back( {exchange_vars[i],i} );

  if constexpr (target == Target::LEAVES || target == Target::BOTH) 
  {
    auto Uexchange = U_.getAccessor(field_info);
    ghost_comm.exchange_ghosts_at_level( U_.getAccessor(field_info), level );
  }
  if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH) 
  {
    auto Uexchange = U_.getAccessor_intermediate(field_info);
    ghost_comm.exchange_intermediate_ghosts_at_level( Uexchange, level );
  }
};

template <Target target, class GhostComm >
void GravitySolver_multigrid::reduce_ghosts_at_level(UserData& U_, const level_t level, const std::vector< std::string >& exchange_vars, GhostComm& ghost_comm)
{
  std::vector<UserData::FieldAccessor::FieldInfo> field_info;
  for(uint8_t i(0); i < exchange_vars.size(); i++)
    field_info.push_back( {exchange_vars[i],i} );
  
  if constexpr (target == Target::LEAVES || target == Target::BOTH) 
  {
    auto Uexchange = U_.getAccessor(field_info);
    ghost_comm.reduce_ghosts_at_level( Uexchange, level );
   
  }
  if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH) 
  {
    auto Uexchange = U_.getAccessor_intermediate(field_info);
    ghost_comm.reduce_intermediate_ghosts_at_level( Uexchange, level );
  }
};


/**
 * @brief Rearange octants per AMR level.
*/
GhostCommPair GravitySolver_multigrid::make_ghost_comms()
{
  auto& Uintermediate = pdata->Uintermediate;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  const auto iter_space = Uintermediate.getShape();
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const level_t global_level_max_found = pdata->global_level_max_found;

  GhostCommunicator ghost_comm_minimal(foreach_cell.get_amr_mesh(), iter_space, 1, mpi_comm);
  GhostCommunicator ghost_comm_blockwide(ghost_comm_minimal);

  DYABLO_ASSERT_KOKKOS_DEBUG(
      iter_space.bx == iter_space.by &&
      iter_space.bx == iter_space.bz &&
      iter_space.bx % 2u == 0u,
      "Wrong block shape"
  );

  ghost_comm_minimal.init_intermediates(foreach_cell.get_amr_mesh(), iter_space, 1, mpi_comm);
  ghost_comm_blockwide.init_intermediates(foreach_cell.get_amr_mesh(), iter_space, iter_space.bx, mpi_comm);

  ghost_comm_minimal.sort_ghosts_by_levels(lmesh, global_level_max_found);
  ghost_comm_blockwide.sort_ghosts_by_levels(lmesh, global_level_max_found);

  ghost_comm_minimal.sort_intermediate_ghosts_by_levels(lmesh, global_level_max_found);
  ghost_comm_blockwide.sort_intermediate_ghosts_by_levels(lmesh, global_level_max_found);

  return {std::move(ghost_comm_minimal), std::move(ghost_comm_blockwide)};
}


/**
 * @brief Find max level in octree.
 * 
*/
void GravitySolver_multigrid::find_max_level()
{
  ForeachCell& foreach_cell = pdata->foreach_cell;
  // Get min/max levels
  Kokkos::MinMax<uint32_t>::value_type minmax_result;
  {
    const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
    // Min/max AMR level
    const size_t numOctants = lmesh.getNumOctants();
    Kokkos::parallel_reduce ( " Get min/max level in AMR " , Kokkos::RangePolicy<>(0, numOctants) ,
      KOKKOS_LAMBDA ( const uint32_t iOct , Kokkos::MinMax<uint32_t>::value_type& minmax_result_tmp ) 
    {
      const level_t level_tmp = lmesh.getLevel({iOct, false});
      if ( level_tmp > minmax_result_tmp.max_val ) minmax_result_tmp.max_val = level_tmp;
      if ( level_tmp < minmax_result_tmp.min_val ) minmax_result_tmp.min_val = level_tmp;
    }, Kokkos::MinMax<uint32_t>(minmax_result));
    DYABLO_ASSERT_KOKKOS_DEBUG( minmax_result.max_val <= lmesh.get_level_max(), "Max level found in AMR should not be higher than that stored when building the tree" );
    DYABLO_ASSERT_KOKKOS_DEBUG( minmax_result.min_val == lmesh.get_level_min(), "Min level found in AMR different from coarse level" );
  }

  const level_t local_level_max_found = minmax_result.max_val;
  const level_t global_level_max_found = MPI_Allreduce_int_max(local_level_max_found);
  pdata->local_level_max_found = local_level_max_found;
  pdata->global_level_max_found = global_level_max_found;

  DYABLO_ASSERT_KOKKOS_DEBUG( pdata->first_mpi_multigrid_level <= pdata->level_coarse, "Full coarse level cannot be common to all processes" );  
}
/**
 * @brief Rearange octants per AMR level.
 * 
 * @param[in,out] amr_mesh AMRmesh.
*/
void GravitySolver_multigrid::create_intermediates( AMRmesh& amr_mesh )
{
  const level_t first_mpi_multigrid_level = pdata->first_mpi_multigrid_level;
  // Create intermediate storage in LightOctree
  amr_mesh.updateLightOctreeWithIntermediates(first_mpi_multigrid_level);
  // Create intermediate storage and ghostmap in amr_mesh
  amr_mesh.init_intermediates(first_mpi_multigrid_level);
  // Add intermediate ghosts to the LightOctree
  amr_mesh.updateLightOctreeWithIntermediates(first_mpi_multigrid_level);
}
/**
 * @brief Rearange octants per AMR level.
 * 
 * @param[in] lmesh LightOctree.
*/
void GravitySolver_multigrid::rearrange_octants_per_level( const LightOctree& lmesh )
{
  count_octants_per_level(lmesh);
  sort_octants_per_level(lmesh);
}
/**
 * @brief Initialise the solution at the coarse multigrid level.
 * 
 * @param[in,out] U_ UserData structure to update
 * @param[in] ghost_comm_minimal Minimal Ghost communicator used for MPI ghost data exchanges.
 * @param[in] scalar_data ScalarSimulationData structure
*/
void GravitySolver_multigrid::initialise_solution( UserData& U_, const GhostCommPair& ghost_comms, ScalarSimulationData& scalar_data )
{
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const int mpi_rank = foreach_cell.get_amr_mesh().getRank();
  const level_t level_coarse = pdata->level_coarse;
  // If not initial step, read potential from last step
  int step = 0;
  try 
  {
    const int iter = scalar_data.get<int>("iter");
    step = iter;
    if (mpi_rank == 0) printf("Step = %d\n", step);
  } 
  catch (const std::runtime_error& e) 
  {
    if (mpi_rank == 0) std::cerr << "Warning: Could not retrieve 'iter' from scalar_data.\n";
  }

  if (step == 0)
    initialise_lhs_from_rhs<Target::BOTH>(level_coarse);
  else
  {
    copy_multigrid_fields<Target::LEAVES>(level_coarse, level_coarse, kokkos_array<int>(Ifield), kokkos_array<int>(Isolution));
    initialise_lhs_from_rhs<Target::INTERMEDIATES>(level_coarse); // TODO: if we keep intermediate levels, maybe just copy?
  }

  exchange_ghosts_at_level<Target::BOTH>(U_, level_coarse, {"solution"}, ghost_comms.minimal);
}


/**
 * @brief Solves the Poisson equation and updates the gravity field
 * 
 * @param[in,out] U UserData structure to update
 * @param[in] scalar_data ScalarSimulationData structure
*/
void GravitySolver_multigrid::update_gravity_field( UserData& U_, ScalarSimulationData& scalar_data )
{

  pdata->timers.get("GravitySolver_multigrid").start();

  ForeachCell& foreach_cell = pdata->foreach_cell;
  const int mpi_rank = foreach_cell.get_amr_mesh().getRank();
  auto& amr_mesh = foreach_cell.get_amr_mesh();

  pdata->timers.get("Prepare Multigrid").start();
  // Find max level in octree
  find_max_level();
  const level_t local_level_max_found = pdata->local_level_max_found;
  // Create intermediate octs
  create_intermediates(amr_mesh);
  const LightOctree& lmesh = amr_mesh.getLightOctree();
  const level_t level_coarse = pdata->level_coarse = lmesh.get_level_min();


  // FIXME: Currently, we need to use Uintermediate.getShape() instead of U.getShape(), as the latter is not updated with new lmesh.
  U_.new_fields({"field", "solution", "rhs",  "res", "mask", "phix", "phiy", "phiz" });
  U_.new_intermediate_fields( {"rho","gphi", "field", "solution", "rhs", "res", "mask"} ); 
  const std::vector<UserData_fields::FieldAccessor_FieldInfo> fields_info = {
    {"rho", Irho},
    {"gphi", Iphi},
    {"field", Ifield},
    {"solution", Isolution},
    {"rhs", Irhs},
    {"res", Iresidual},
    {"mask", Imask},
  };

  std::vector<UserData_fields::FieldAccessor_FieldInfo> fields_info_leaves(fields_info);
  fields_info_leaves.push_back({"gx", Igx});
  fields_info_leaves.push_back({"gy", Igy});
  fields_info_leaves.push_back({"gz", Igz});
  fields_info_leaves.push_back({"phix", Iphix});
  fields_info_leaves.push_back({"phiy", Iphiy});
  fields_info_leaves.push_back({"phiz", Iphiz});

  UserData::FieldAccessor U = U_.getAccessor({fields_info_leaves});
  UserData::FieldAccessor Uintermediate = U_.getAccessor_intermediate({fields_info});
  pdata->U = U;
  pdata->Uintermediate = Uintermediate;
 
  // Compute ghost communicators
  auto ghost_comms = make_ghost_comms();
  
  // Count and list octants per level
  rearrange_octants_per_level(lmesh);

  initialise_rhs(U_, ghost_comms, scalar_data);
  copy_multigrid_fields<Target::ALL>(level_coarse, local_level_max_found, kokkos_array<int>(Iphi), kokkos_array<int>(Ifield));
  initialise_solution(U_, ghost_comms, scalar_data);
  pdata->timers.get("Prepare Multigrid").stop();

  pdata->timers.get("Multigrid").start();
  Multigrid<GravitySolver_multigrid> mg(*this);
  mg.solve(U_, ghost_comms);
  pdata->timers.get("Multigrid").stop();
  // Update force field in U from potential
  copy_multigrid_fields<Target::ALL>(level_coarse, local_level_max_found, kokkos_array<int>(Ifield), kokkos_array<int>(Iphi));

  if (mpi_rank == 0) printf("Now compute Force\n");
  pdata->timers.get("Force").start();
  gradient_5pt(); 
  pdata->timers.get("Force").stop();

  // FIXME: This only removes the keys in the map, not the actual data which is still stored in memory
  for (std::string name : {"field", "solution", "rhs",  "res", "mask", "phix", "phiy", "phiz" })
    U_.delete_field(name);
  
  U_.erase_intermediate_field();
  amr_mesh.deleteIntermediates();
  U_.update_lightOctree(lmesh);

  if (mpi_rank == 0) printf("Out of multigrid\n");

  pdata->timers.get("GravitySolver_multigrid").stop();
}

}// namespace dyablo

FACTORY_REGISTER( dyablo::GravitySolverFactory, dyablo::GravitySolver_multigrid, "GravitySolver_multigrid" );
