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
  uint32_t Npre, Npost;

  UserData::FieldAccessor U;
  UserData::FieldAccessor_fulltree Ufulltree;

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
      configMap.getValue<uint32_t>("gravity", "first_mpi_multigrid_level", 0),
      configMap.getValue<int>("gravity", "mg_amr_level_range", 3),
      4, 4, 4,    // level coarse, local_level_max_found, global_level_max_found
      configMap.getValue<uint32_t>("gravity", "Npre", 2),
      configMap.getValue<uint32_t>("gravity", "Npost", 1),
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
  auto& Ufulltree = pdata->Ufulltree;
  const auto iter_space = U.getShape();
  const real_t xmin = pdata->xmin, ymin = pdata->ymin, zmin = pdata->zmin;
  const real_t xmax = pdata->xmax, ymax = pdata->ymax, zmax = pdata->zmax;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr Kokkos::Array< VarIndex, 3 > IG = {Igx, Igy, Igz};
  constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  constexpr int BIGGER_CELL = CellIndex::INVALID;

  foreach_cell.foreach_cell("Gravity_mg::construct_force_field", iter_space, 
    KOKKOS_LAMBDA(const CellIndex& iCell)
  { 
    ForeachCell::SearchMode_intermediates search_neighbor(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::INVALID);
    const level_t level = lmesh.getLevel(iCell.iOct);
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
      const CellIndex iCell_L = iCell.getNeighbor(offset, search_neighbor);
      offset[dir] = 1;
      const CellIndex iCell_R = iCell.getNeighbor(offset, search_neighbor);

      if (BIGGER_CELL == iCell_L.status)
      {
        real_t phi_L = U.at(iCell, IP[dir]);
        real_t phi_R = Ufulltree.at(iCell_R, Iphi);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        constexpr real_t f_L = 4./3.;
        constexpr real_t f_C = -1.0;
        constexpr real_t f_R = -1./3.;
        U.at(iCell, IG[dir]) = (f_L * phi_L + f_C * phi_C + f_R * phi_R)/size[dir];
      }
      else if (BIGGER_CELL == iCell_R.status)
      {
        real_t phi_L = Ufulltree.at(iCell_L, Iphi);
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
        real_t phi_L = Ufulltree.at(iCell_L, Iphi);
        real_t phi_R = Ufulltree.at(iCell_R, Iphi);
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
  auto& Ufulltree = pdata->Ufulltree;
  const auto iter_space = U.getShape();
  const real_t xmin = pdata->xmin, ymin = pdata->ymin, zmin = pdata->zmin;
  const real_t xmax = pdata->xmax, ymax = pdata->ymax, zmax = pdata->zmax;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr Kokkos::Array< VarIndex, 3 > IG = {Igx, Igy, Igz};
  constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  constexpr int BIGGER_CELL = CellIndex::INVALID;

  foreach_cell.foreach_cell("Gravity_mg::construct_force_field", iter_space, 
    KOKKOS_LAMBDA(const CellIndex& iCell)
  { 
    ForeachCell::SearchMode_intermediates search_neighbor(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::INVALID);
    const level_t level = lmesh.getLevel(iCell.iOct);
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
      const CellIndex iCell_L = iCell.getNeighbor(offset, search_neighbor);
      offset[dir] = -2;
      const CellIndex iCell_2L = iCell.getNeighbor(offset, search_neighbor);
      offset[dir] = 1;
      const CellIndex iCell_R = iCell.getNeighbor(offset, search_neighbor);
      offset[dir] = 2;
      const CellIndex iCell_2R = iCell.getNeighbor(offset, search_neighbor);

      if (BIGGER_CELL == iCell_L.status)
      {
        real_t phi_L = U.at(iCell, IP[dir]);
        real_t phi_R = Ufulltree.at(iCell_R, Iphi);
        real_t phi_2R = Ufulltree.at(iCell_2R, Iphi);
        if( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0.;
        if( BC_ABSORBING == boundarycondition[dir] && iCell_2R.is_boundary() ) phi_2R = 0.; 
        constexpr real_t f_L = 16./15.;
        constexpr real_t f_C = -0.5;
        constexpr real_t f_R = -2./3.;
        constexpr real_t f_2R = 1./10.;
        U.at(iCell, IG[dir]) = (f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R)/size[dir];
      }
      else if (BIGGER_CELL == iCell_R.status)
      {
        real_t phi_2L = Ufulltree.at(iCell_2L, Iphi);
        real_t phi_L = Ufulltree.at(iCell_L, Iphi);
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
      else if (BIGGER_CELL == iCell_2L.status)
      {
        real_t phi_2L = U.at(iCell_L, IP[dir]);
        real_t phi_L = U.at(iCell_L, Iphi);
        real_t phi_R = Ufulltree.at(iCell_R, Iphi);
        real_t phi_2R = Ufulltree.at(iCell_2R, Iphi);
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
      else if (BIGGER_CELL == iCell_2R.status)
      {
        real_t phi_2L = Ufulltree.at(iCell_2L, Iphi);
        real_t phi_L = Ufulltree.at(iCell_L, Iphi);
        real_t phi_R = U.at(iCell_R, Iphi);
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
        real_t phi_2L = Ufulltree.at(iCell_2L, Iphi);
        real_t phi_L = Ufulltree.at(iCell_L, Iphi);
        real_t phi_R = Ufulltree.at(iCell_R, Iphi);
        real_t phi_2R = Ufulltree.at(iCell_2R, Iphi);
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
  auto& Ufulltree = pdata->Ufulltree;
  const auto iter_space = U.getShape();
  const real_t xmin = pdata->xmin, ymin = pdata->ymin, zmin = pdata->zmin;
  const real_t xmax = pdata->xmax, ymax = pdata->ymax, zmax = pdata->zmax;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr Kokkos::Array< VarIndex, 3 > IG = {Igx, Igy, Igz};
  constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  constexpr int BIGGER_CELL = CellIndex::INVALID;

  foreach_cell.foreach_cell("Gravity_mg::construct_force_field", iter_space, 
    KOKKOS_LAMBDA(const CellIndex& iCell)
  { 
    ForeachCell::SearchMode_intermediates search_neighbor(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::INVALID);
    const level_t level = lmesh.getLevel(iCell.iOct);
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
      const CellIndex iCell_L = iCell.getNeighbor(offset, search_neighbor);
      offset[dir] = -2;
      const CellIndex iCell_2L = iCell.getNeighbor(offset, search_neighbor);
      offset[dir] = -3;
      const CellIndex iCell_3L = iCell.getNeighbor(offset, search_neighbor);
      offset[dir] = 1;
      const CellIndex iCell_R = iCell.getNeighbor(offset, search_neighbor);
      offset[dir] = 2;
      const CellIndex iCell_2R = iCell.getNeighbor(offset, search_neighbor);
      offset[dir] = 3;
      const CellIndex iCell_3R = iCell.getNeighbor(offset, search_neighbor);

      if (BIGGER_CELL == iCell_L.status)
      {
        real_t phi_L = U.at(iCell, IP[dir]);
        real_t phi_R = Ufulltree.at(iCell_R, Iphi);
        real_t phi_2R = Ufulltree.at(iCell_2R, Iphi);
        real_t phi_3R = Ufulltree.at(iCell_3R, Iphi);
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
      else if (BIGGER_CELL == iCell_R.status)
      {
        real_t phi_3L = Ufulltree.at(iCell_3L, Iphi);
        real_t phi_2L = Ufulltree.at(iCell_2L, Iphi);
        real_t phi_L = Ufulltree.at(iCell_L, Iphi);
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
      else if (BIGGER_CELL == iCell_2L.status)
      {
        real_t phi_2L = U.at(iCell_L, IP[dir]);
        real_t phi_L = U.at(iCell_L, Iphi);
        real_t phi_R = Ufulltree.at(iCell_R, Iphi);
        real_t phi_2R = Ufulltree.at(iCell_2R, Iphi);
        real_t phi_3R = Ufulltree.at(iCell_3R, Iphi);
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
      else if (BIGGER_CELL == iCell_2R.status)
      {
        real_t phi_3L = Ufulltree.at(iCell_3L, Iphi);
        real_t phi_2L = Ufulltree.at(iCell_2L, Iphi);
        real_t phi_L = Ufulltree.at(iCell_L, Iphi);
        real_t phi_R = U.at(iCell_R, Iphi);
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
      else if (BIGGER_CELL == iCell_3L.status)
      {
        real_t phi_3L = U.at(iCell_2L, IP[dir]);
        real_t phi_2L = U.at(iCell_2L, Iphi);
        real_t phi_L = Ufulltree.at(iCell_L, Iphi);
        real_t phi_R = Ufulltree.at(iCell_R, Iphi);
        real_t phi_2R = Ufulltree.at(iCell_2R, Iphi);
        real_t phi_3R = Ufulltree.at(iCell_3R, Iphi);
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
          else if (BIGGER_CELL == iCell_3R.status)
      {
        real_t phi_3L = Ufulltree.at(iCell_3L, Iphi);
        real_t phi_2L = Ufulltree.at(iCell_2L, Iphi);
        real_t phi_L = Ufulltree.at(iCell_L, Iphi);
        real_t phi_R = Ufulltree.at(iCell_R, Iphi);
        real_t phi_2R = U.at(iCell_2R, Iphi);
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
        real_t phi_3L = Ufulltree.at(iCell_3L, Iphi);
        real_t phi_2L = Ufulltree.at(iCell_2L, Iphi);
        real_t phi_L = Ufulltree.at(iCell_L, Iphi);
        real_t phi_R = Ufulltree.at(iCell_R, Iphi);
        real_t phi_2R = Ufulltree.at(iCell_2R, Iphi);
        real_t phi_3R = Ufulltree.at(iCell_3R, Iphi);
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
void GravitySolver_multigrid::initialise_rhs(UserData& U_, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels, ScalarSimulationData& scalar_data) 
{
  ForeachCell& foreach_cell = pdata->foreach_cell;
  auto& U = pdata->U;
  auto& Ufulltree = pdata->Ufulltree;
  const auto iter_space = U.getShape();
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const int mpi_rank = mpi_comm.MPI_Comm_rank();
  const bool has_MPI = mpi_comm.MPI_Comm_size() > 1;
  const level_t level_coarse = pdata->level_coarse;
  const level_t global_max_level_found = pdata->global_level_max_found;

  // Compute rho mean
  real_t rho_mean = 0.;
  const real_t xmin(pdata->xmin), ymin(pdata->ymin), zmin(pdata->zmin);
  const real_t xmax(pdata->xmax), ymax(pdata->ymax), zmax(pdata->zmax);
  
  foreach_cell.reduce_cell("Compute rho_mean", iter_space,
    KOKKOS_LAMBDA(const CellIndex & iCell, real_t & update_rhomean)
  {
    const level_t level = lmesh.getLevel(iCell.iOct);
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
  // Apply restriction up to coarse level
  if (has_MPI) multigrid_utils::exchange_ghosts_at_level<Target::LEAVES_LOCAL>(U_, global_max_level_found, {"rho"}, ghost_comms, subset_levels);
  constexpr bool without_mask_filter = false;
  for (level_t level = global_max_level_found - 1; level >= level_coarse; level--)
  {
    multigrid_utils::restriction_from_parents<Target::INTERMEDIATES_LOCAL, without_mask_filter>(foreach_cell, Ufulltree, level, iterationspace_levels, kokkos_array<int>(Irho), kokkos_array<int>(Irho));
    if (has_MPI) multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(U_, level, {"rho"}, ghost_comms, subset_levels);
  }
  // Compute RHS
  constexpr bool with_leaves_local = true;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_leaves_ghost = false;
  constexpr bool without_intermediates_ghost = false;
  ForeachCell::IterationSpace_fullArray_impl<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost> iter_space_fulltree(Ufulltree.getShape());
  foreach_cell.foreach_cell("Set RHS of Laplacian, based on rho", iter_space_fulltree,
    KOKKOS_LAMBDA(const CellIndex& iCell)
  {
    Ufulltree.at(iCell, Irhs) = four_Pi_G*(Ufulltree.at(iCell, Irho)-rho_mean);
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
void GravitySolver_multigrid::initialise_lhs_from_rhs(const level_t level, IterationSpace_levels& iterationspace_levels)
{
  auto& U = pdata->Ufulltree;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const auto iter_space = U.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };

  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool leaves_ghost = has_leaves_ghost<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool intermediates_ghost = has_intermediates_ghost<target>();

  const real_t factor = - 1.0 / (2.0 / (size[IX]*size[IX]) + 2.0 / (size[IY]*size[IY]) + 2.0 / (size[IZ]*size[IZ]));

  auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level, iter_space);
  foreach_cell.foreach_cell("Initialise potential", iter_space_level,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    U.at(iCell, Isolution) = U.at(iCell, Irhs) * factor;
  });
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

/**
 * @brief Initialise the solution at the coarse multigrid level.
 * 
 * @param[in,out] U_ UserData structure to update
 * @param[in] ghost_comm_minimal Minimal Ghost communicator used for MPI ghost data exchanges.
 * @param[in] scalar_data ScalarSimulationData structure
*/
void GravitySolver_multigrid::initialise_solution( UserData& U_, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels, ScalarSimulationData& scalar_data )
{
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool has_MPI = foreach_cell.get_amr_mesh().getMpiComm().MPI_Comm_size() > 1;
  const int mpi_rank = foreach_cell.get_amr_mesh().getMpiComm().MPI_Comm_rank();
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
    initialise_lhs_from_rhs<Target::LOCALS>(level_coarse, iterationspace_levels);
  else
  {
    multigrid_utils::copy_fields<Target::LEAVES_LOCAL>(foreach_cell, pdata->U, level_coarse, iterationspace_levels, kokkos_array<int>(Ifield), kokkos_array<int>(Isolution));
    initialise_lhs_from_rhs<Target::INTERMEDIATES_LOCAL>(level_coarse, iterationspace_levels); // TODO: if we keep intermediate levels, maybe just copy?
  }

  if (has_MPI) multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(U_, level_coarse, {"solution"}, ghost_comms, subset_levels);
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
  auto& amr_mesh = foreach_cell.get_amr_mesh();
  const LightOctree& lmesh = amr_mesh.getLightOctree();
  const int mpi_rank = amr_mesh.getMpiComm().MPI_Comm_rank();

  pdata->timers.get("Prepare Multigrid").start();

  // Find max level in octree
  auto max_levels = multigrid_utils::find_max_levels(foreach_cell);
  pdata->global_level_max_found = max_levels.global;
  const level_t local_level_max_found = pdata->local_level_max_found = max_levels.local;
  const level_t level_coarse = pdata->level_coarse = amr_mesh.get_level_min();

  DYABLO_ASSERT_HOST_RELEASE( pdata->first_mpi_multigrid_level == 0, "Do not specify first_mpi_multigrid_level. It is unsupported at the moment." );  
  //DYABLO_ASSERT_KOKKOS_DEBUG( pdata->first_mpi_multigrid_level <= level_coarse, "Full coarse level cannot be common to all processes" );  
  DYABLO_ASSERT_KOKKOS_DEBUG( pdata->mg_amr_level_range > 0, "AMR level range should be superior to zero" )

  U_.new_fields({"field", "solution", "rhs",  "res", "mask", "phix", "phiy", "phiz", "tmp" });
  U_.new_intermediate_fields( {"rho","gphi", "field", "solution", "rhs", "res", "mask", "phix", "phiy", "phiz", "tmp"} ); 
  const std::vector<UserData::FieldAccessor_FieldInfo> fields_info = {
    {"rho", Irho},
    {"gphi", Iphi},
    {"field", Ifield}, // TODO: Not sure if fields is needed, maybe use directly phi?
    {"solution", Isolution},
    {"rhs", Irhs},
    {"res", Iresidual},
    {"mask", Imask},
    {"tmp", Itmp},
    {"phix", Iphix},
    {"phiy", Iphiy},
    {"phiz", Iphiz} // TODO: These should only exist for leaves
  };

  std::vector<UserData::FieldAccessor_FieldInfo> fields_info_leaves(fields_info);
  fields_info_leaves.push_back({"gx", Igx});
  fields_info_leaves.push_back({"gy", Igy});
  fields_info_leaves.push_back({"gz", Igz});

  UserData::FieldAccessor U = U_.getAccessor({fields_info_leaves});
  UserData::FieldAccessor_fulltree Ufulltree = U_.getAccessor_fulltree({fields_info});
  pdata->U = U;
  pdata->Ufulltree = Ufulltree;

  // Compute ghost communicators
  auto ghost_comms = multigrid_utils::make_ghost_comms(amr_mesh, U.getShape(), 1);
  
  Subset_levels subset_levels( lmesh, amr_mesh.get_level_max() );
  IterationSpace_levels iterationspace_levels( lmesh, amr_mesh.get_level_max() );


  initialise_rhs(U_, iterationspace_levels, ghost_comms, subset_levels, scalar_data);
  for (level_t level = level_coarse; level <= local_level_max_found; level++)
    multigrid_utils::copy_fields<Target::ALL>(foreach_cell, pdata->Ufulltree, level, iterationspace_levels, kokkos_array<int>(Iphi), kokkos_array<int>(Ifield));
  
  initialise_solution(U_, iterationspace_levels, ghost_comms, subset_levels, scalar_data);
  pdata->timers.get("Prepare Multigrid").stop();

  pdata->timers.get("Multigrid").start();
  Multigrid<GravitySolver_multigrid> mg(*this);
  mg.solve(U_, iterationspace_levels, ghost_comms, subset_levels);
  pdata->timers.get("Multigrid").stop();
  // Update force field in U from potential
  for (level_t level = level_coarse; level <= local_level_max_found; level++)
    multigrid_utils::copy_fields<Target::ALL>(foreach_cell, Ufulltree, level, iterationspace_levels, kokkos_array<int>(Ifield), kokkos_array<int>(Iphi));

  if (mpi_rank == 0) printf("Now compute Force\n");

  //TODO: Check this
  GhostCommunicator_full_blocks ghost_comm_full_blocks(amr_mesh, U.getShape(), -1);
  auto Uexchange = U_.getAccessor({{"gphi", Iphi}});
  ghost_comm_full_blocks.exchange_ghosts(Uexchange);

  pdata->timers.get("Force").start();
  gradient_5pt(); 
  pdata->timers.get("Force").stop();

  //FIXME: Keep fields between steps?
  for (std::string name : {"field", "solution", "rhs",  "res", "mask", "phix", "phiy", "phiz", "tmp" })
    U_.delete_field(name);
    
  U_.clear_intermediates();

  if (mpi_rank == 0) printf("Out of multigrid\n");

  pdata->timers.get("GravitySolver_multigrid").stop();
}

}// namespace dyablo

FACTORY_REGISTER( dyablo::GravitySolverFactory, dyablo::GravitySolver_multigrid, "GravitySolver_multigrid" );
