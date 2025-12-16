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
using MG = Multigrid<GravitySolver_multigrid>;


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
  int mg_amr_level_range;
  level_t level_coarse, local_level_max_found, global_level_max_found;
  uint32_t Npre, Npost, Ncycles;

  OctreeByLevel octree_by_level;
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
      configMap.getValue<int>("gravity", "mg_amr_level_range", 4),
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
        real_t phi_R = MG::get_field_value(U, Uintermediate, iCell_R, Iphi);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        constexpr real_t f_L = 4./3.;
        constexpr real_t f_C = -1.0;
        constexpr real_t f_R = -1./3.;
        U.at(iCell, IG[dir]) = (f_L * phi_L + f_C * phi_C + f_R * phi_R)/size[dir];
      }
      else if (CellIndex::BIGGER == iCell_R.status)
      {
        real_t phi_L = MG::get_field_value(U, Uintermediate, iCell_L, Iphi);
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
        real_t phi_L = MG::get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = MG::get_field_value(U, Uintermediate, iCell_R, Iphi);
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
        real_t phi_R = MG::get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = MG::get_field_value(U, Uintermediate, iCell_2R, Iphi);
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
        real_t phi_2L = MG::get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = MG::get_field_value(U, Uintermediate, iCell_L, Iphi);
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
        real_t phi_L = MG::get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = MG::get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = MG::get_field_value(U, Uintermediate, iCell_2R, Iphi);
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
        real_t phi_2L = MG::get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = MG::get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = MG::get_field_value(U, Uintermediate, iCell_R, Iphi);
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
        real_t phi_2L = MG::get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = MG::get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = MG::get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = MG::get_field_value(U, Uintermediate, iCell_2R, Iphi);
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
        real_t phi_R = MG::get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = MG::get_field_value(U, Uintermediate, iCell_2R, Iphi);
        real_t phi_3R = MG::get_field_value(U, Uintermediate, iCell_3R, Iphi);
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
        real_t phi_3L = MG::get_field_value(U, Uintermediate, iCell_3L, Iphi);
        real_t phi_2L = MG::get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = MG::get_field_value(U, Uintermediate, iCell_L, Iphi);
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
        real_t phi_L = MG::get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = MG::get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = MG::get_field_value(U, Uintermediate, iCell_2R, Iphi);
        real_t phi_3R = MG::get_field_value(U, Uintermediate, iCell_3R, Iphi);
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
        real_t phi_3L = MG::get_field_value(U, Uintermediate, iCell_3L, Iphi);
        real_t phi_2L = MG::get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = MG::get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = MG::get_field_value(U, Uintermediate, iCell_R, Iphi);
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
        real_t phi_2L = MG::get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = MG::get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = MG::get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = MG::get_field_value(U, Uintermediate, iCell_2R, Iphi);
        real_t phi_3R = MG::get_field_value(U, Uintermediate, iCell_3R, Iphi);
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
        real_t phi_3L = MG::get_field_value(U, Uintermediate, iCell_3L, Iphi);
        real_t phi_2L = MG::get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = MG::get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = MG::get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = MG::get_field_value(U, Uintermediate, iCell_2R, Iphi);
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
        real_t phi_3L = MG::get_field_value(U, Uintermediate, iCell_3L, Iphi);
        real_t phi_2L = MG::get_field_value(U, Uintermediate, iCell_2L, Iphi);
        real_t phi_L = MG::get_field_value(U, Uintermediate, iCell_L, Iphi);
        real_t phi_R = MG::get_field_value(U, Uintermediate, iCell_R, Iphi);
        real_t phi_2R = MG::get_field_value(U, Uintermediate, iCell_2R, Iphi);
        real_t phi_3R = MG::get_field_value(U, Uintermediate, iCell_3R, Iphi);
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

/**
 * @brief Compute and initialize the right-hand side (RHS) for the Poisson equation.
 *
 * This routine sets the RHS of the discrete Laplacian to 4πG (ρ - ⟨ρ⟩) 
 * for both the leaf and intermediate field accessors.
 *
 * @param[in,out] U_         UserData wrapper used to obtain field accessors
 * @param[in]     ghost_comms Pair of ghost communicators (blockwide/minimal)
 * @param[in]     scalar_data ScalarSimulationData container.
 */
void GravitySolver_multigrid::initialise_rhs(UserData& U_, const GhostCommPair& ghost_comms, ScalarSimulationData& scalar_data) 
{
  ForeachCell& foreach_cell = pdata->foreach_cell;
  auto& U = pdata->U;
  auto& Uintermediate = pdata->Uintermediate;
  const auto iter_space = Uintermediate.getShape();
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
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
  mpi_comm.MPI_Allreduce( &rho_mean, &rho_mean, 1, MpiComm::MPI_Op_t::SUM );
  rho_mean /= Vtot;
  if (mpi_rank == 0) printf("rhomean = %.5e\n", rho_mean);

  const bool cosmo_run = pdata->cosmo_run;
  real_t aexp = 1.;
  if( cosmo_run )
    aexp = scalar_data.get<real_t>("aexp");
  const real_t four_Pi_G = Units::physical_to_supercomoving<decltype(Units::NEWTON_G())>(pdata->four_Pi_G_physical, aexp);

  // Compute rho on intermediate levels
  for( level_t level = level_coarse + 1; level <= global_max_level_found; level++ )
    mesh_utils::restriction_from_children<Target::LEAVES>(foreach_cell, U, Uintermediate, pdata->octree_by_level, level_coarse, level, kokkos_array<int>(Irho), kokkos_array<int>(Irho));
  for( level_t level = level_coarse; level < global_max_level_found; level++ )
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"rho"}, ghost_comms.blockwide);

  // Compute RHS
  foreach_cell.foreach_cell("Set RHS of Laplacian, based on rho", iter_space,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    U.at(iCell, Irhs) = four_Pi_G*(U.at(iCell, Irho)-rho_mean);
  });
  const auto octs_intermediate = pdata->octree_by_level.get_subview_octs<Target::INTERMEDIATES>(level_coarse, global_max_level_found);
  foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>( "Set RHS of Laplacian, based on rho", iter_space, octs_intermediate,
    KOKKOS_LAMBDA(const CellIndex& iCell)
  {
    Uintermediate.at( iCell, Irhs ) = four_Pi_G*(Uintermediate.at(iCell, Irho)-rho_mean);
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
    const auto octs = pdata->octree_by_level.get_subview_octs<Target::LEAVES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Initialise potential", iter_space, octs,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      U.at(iCell, Isolution) = U.at(iCell, Irhs) * factor;
    });
  }

  if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH || target == Target::ALL_INTERMEDIATES || target == Target::ALL) 
  {
    const auto octs_intermediate = pdata->octree_by_level.get_subview_octs<Target::INTERMEDIATES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Initialise potential", iter_space, octs_intermediate,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      Uintermediate.at(iCell, Isolution) = Uintermediate.at(iCell, Irhs) * factor;
    });
  }

  if constexpr (target == Target::GHOST_LEAVES || target == Target::BOTH_GHOSTS || target == Target::ALL_LEAVES || target == Target::ALL) 
  {
    const auto octs_ghost = pdata->octree_by_level.get_subview_octs<Target::GHOST_LEAVES>(level);
    foreach_cell.foreach_cell_in_octants<Ghosts, Leaves>("Initialise potential", iter_space, octs_ghost,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      U.at(iCell, Isolution) = U.at(iCell, Irhs) * factor;
    });
  }

  if constexpr (target == Target::GHOST_INTERMEDIATES || target == Target::BOTH_GHOSTS || target == Target::ALL_INTERMEDIATES || target == Target::ALL) 
  {
    const auto octs_intermediate_ghost = pdata->octree_by_level.get_subview_octs<Target::GHOST_INTERMEDIATES>(level);
    foreach_cell.foreach_cell_in_octants<Ghosts, Intermediates>("Initialise potential", iter_space, octs_intermediate_ghost,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      Uintermediate.at(iCell, Isolution) = Uintermediate.at(iCell, Irhs) * factor;
    }); 
  }
};


/**
 * @brief Returns the finite-difference second-derivative coefficients for a uniform grid stencil.
 *
 * The returned triple corresponds to the standard centered 3-point second-derivative
 * finite-difference coefficients: {coeff_{i-1}, coeff_i, coeff_{i+1}} = {1, -2, 1}.
 *
 * @return Kokkos::Array<real_t,3> The uniform stencil coefficients {1.0, -2.0, 1.0}.
 */
KOKKOS_INLINE_FUNCTION 
constexpr Kokkos::Array<real_t,3> GravitySolver_multigrid::uniform_stencil_coeff()
{
  return Kokkos::Array<real_t,3>{1.0, -2.0, 1.0};
}


/**
 * @brief Returns non-uniform finite-difference stencil coefficients for a 3-point second derivative.
 *
 * Template parameter `isCoarserOnLeft` toggles which side of the stencil has the coarser spacing.
 * The returned array has the form {c_{i-1}, c_i, c_{i+1}} and corresponds to a compact
 * 3-point formula appropriate when the neighboring cell sizes are not symmetric, given by [-0.5,0,1] or [-1,0,0.5].
 *
 * @tparam isCoarserOnLeft boolean compile-time flag selecting the coefficient ordering.
 * @return Kokkos::Array<real_t,3> The non-uniform stencil coefficients.
 */
template <bool isCoarserOnLeft>
KOKKOS_INLINE_FUNCTION
constexpr Kokkos::Array<real_t,3> GravitySolver_multigrid::nonuniform_stencil_coeff() 
{
  return isCoarserOnLeft ?  Kokkos::Array<real_t,3>{8.0/3.0, -4.0, 4.0/3.0}
                          : Kokkos::Array<real_t,3>{4.0/3.0, -4.0, 8.0/3.0};  // Is Coarser on right
}


/**
 * @brief Compute asymmetric finite-difference stencil coefficients for two adjacent intervals.
 *
 * Given two adjacent interval widths `a` (left) and `b` (right), this function returns a
 * consistent 3-point finite-difference coefficient triple approximating the second derivative
 * at the central node using points at -a, 0 and +b. The returned coefficients are:
 *
 * @param[in] a Left interval length (distance from center to left sample).
 * @param[in] b Right interval length (distance from center to right sample).
 * @return Kokkos::Array<real_t,3> The asymmetric stencil coefficients {c_left, c_center, c_right}.
 */
KOKKOS_INLINE_FUNCTION
Kokkos::Array<real_t,3> GravitySolver_multigrid::asymmetric_stencil_coeff(const real_t& a, const real_t& b)
{
  return Kokkos::Array<real_t,3>{ 2.0 / (a * (a + b)), 
                                  -2.0 / (a * b),
                                  2.0 / (b * (a + b))};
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

//} // namespace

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
    mesh_utils::copy_fields<Target::LEAVES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level_coarse, level_coarse, kokkos_array<int>(Ifield), kokkos_array<int>(Isolution));
    initialise_lhs_from_rhs<Target::INTERMEDIATES>(level_coarse); // TODO: if we keep intermediate levels, maybe just copy?
  }

  mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level_coarse, {"solution"}, ghost_comms.minimal);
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
  auto max_levels = mesh_utils::find_max_levels(foreach_cell);
  pdata->global_level_max_found = max_levels.global;
  const level_t local_level_max_found = pdata->local_level_max_found = max_levels.local;

  // Create intermediate octs
  create_intermediates(amr_mesh);
  const LightOctree& lmesh = amr_mesh.getLightOctree();
  const level_t level_coarse = pdata->level_coarse = lmesh.get_level_min();
  DYABLO_ASSERT_KOKKOS_DEBUG( pdata->first_mpi_multigrid_level <= level_coarse, "Full coarse level cannot be common to all processes" );  
  DYABLO_ASSERT_KOKKOS_DEBUG( pdata->mg_amr_level_range > 0, "AMR level range should be superior to zero" )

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
  auto ghost_comms = mesh_utils::make_ghost_comms(foreach_cell, Uintermediate.getShape(), pdata->global_level_max_found);
  
  // Count and list octants per level
  pdata->octree_by_level = OctreeByLevel(lmesh, mpi_rank); 

  initialise_rhs(U_, ghost_comms, scalar_data);
  mesh_utils::copy_fields<Target::ALL>(foreach_cell, U, Uintermediate, pdata->octree_by_level, level_coarse, local_level_max_found, kokkos_array<int>(Iphi), kokkos_array<int>(Ifield));
  initialise_solution(U_, ghost_comms, scalar_data);
  pdata->timers.get("Prepare Multigrid").stop();

  pdata->timers.get("Multigrid").start();
  Multigrid<GravitySolver_multigrid> mg(*this);
  mg.solve(U_, ghost_comms);
  pdata->timers.get("Multigrid").stop();
  // Update force field in U from potential
  mesh_utils::copy_fields<Target::ALL>(foreach_cell, U, Uintermediate, pdata->octree_by_level, level_coarse, local_level_max_found, kokkos_array<int>(Ifield), kokkos_array<int>(Iphi));

  if (mpi_rank == 0) printf("Now compute Force\n");

  GhostCommunicator_full_blocks ghost_comm_full_blocks(amr_mesh, U.getShape(), -1);
  auto Uexchange = U_.getAccessor({{"gphi", Iphi}});
  ghost_comm_full_blocks.exchange_ghosts(Uexchange);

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
