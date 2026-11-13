#include "GravitySolver_multigrid.h"

#include "morton_utils.h"
#include "utils/monitoring/Timers.h"
#include "mpi/GhostCommunicator.h"
#include "foreach_cell/ForeachCell_utils.h"
#include <mpi.h>
#include "utils/misc/dyablo_tuple.h"

namespace dyablo { 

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
  bool cosmo_run;
  real_t four_Pi_G_physical;
  real_t MG_eps;
  uint32_t level_nompi;
  int mg_amr_level_range;
  uint32_t Npre, Npost;

  UserData::FieldAccessor U;
  UserData::FieldAccessor_fulltree Ufulltree;
  std::unique_ptr<UniformGrid> uniform_grid;
};

/*
  Within Multigrid, boundary conditions are either periodic or Dirichlet with value 0.
*/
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
      configMap.getValue<bool>("cosmology", "active", false),
      -1.0, // gravity_constant 4*Pi*G, defined later
      configMap.getValue<real_t>("gravity", "MG_eps", 1E-2),
      configMap.getValue<uint32_t>("gravity", "level_nompi", 3),
      configMap.getValue<int>("gravity", "mg_amr_level_range", 3),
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

template<ComponentIndex3D dir, typename Array_t>
KOKKOS_INLINE_FUNCTION
real_t gradient_3pt_kernel(const Array_t& Ufulltree, const CellIndex& iCell, const real_t phi_C, const real_t phi_face, const ForeachCell::SearchMode_intermediates& search_neighbor)
{
  constexpr auto BIGGER_CELL = CellIndex::Status::INVALID;
  real_t phi_L(0.), phi_R(0);
  auto iCell_L_status = iCell.getNeighborStatus(-(dir==IX), -(dir==IY), -(dir==IZ), search_neighbor);
  auto iCell_R_status = iCell.getNeighborStatus((dir==IX), (dir==IY), (dir==IZ), search_neighbor);
  CellIndex iCell_L, iCell_R;

  const bool compute_L = (BIGGER_CELL != iCell_L_status && !CellIndex::is_boundary(iCell_L_status) );
  const bool compute_R = (BIGGER_CELL != iCell_R_status && !CellIndex::is_boundary(iCell_R_status) );
  using StatusFilter_t = CellIndex::StatusFilter<CellIndex::Status::SAME_SIZE, CellIndex::Status::LOCAL_TO_BLOCK>;

  if (compute_L)
  {
    iCell_L = iCell.getNeighbor<StatusFilter_t>(-(dir==IX), -(dir==IY), -(dir==IZ), search_neighbor, iCell_L_status);
    phi_L = Ufulltree.at(iCell_L, Iphi);
  }
  if (compute_R)
  {
    iCell_R = iCell.getNeighbor<StatusFilter_t>((dir==IX), (dir==IY), (dir==IZ), search_neighbor, iCell_R_status);
    phi_R = Ufulltree.at(iCell_R, Iphi);
  }

  if (compute_L && compute_R)
  {
    constexpr real_t f_L = 0.5;
    constexpr real_t f_R = -0.5;
    return f_L * phi_L + f_R * phi_R;
  }
  else if (compute_L) // && !compute_R
  {
    phi_R = CellIndex::is_boundary(iCell_R_status) ? 0. : phi_face;
    constexpr real_t f_L = 1./3.;
    constexpr real_t f_C = 1.0;
    constexpr real_t f_R = -4./3.;
    return f_L * phi_L + f_C * phi_C + f_R * phi_R;
  }
  else // (!compute_L && compute_R)
  {
    phi_L = CellIndex::is_boundary(iCell_L_status) ? 0. : phi_face;
    constexpr real_t f_L = 4./3.;
    constexpr real_t f_C = -1.0;
    constexpr real_t f_R = -1./3.;
    return f_L * phi_L + f_C * phi_C + f_R * phi_R;
  }
}

template<ComponentIndex3D dir, typename Array1_t, typename Array2_t>
KOKKOS_INLINE_FUNCTION
real_t gradient_5pt_kernel(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const real_t phi_C, const real_t phi_face, const ForeachCell::SearchMode_intermediates& search_neighbor)
{
  constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};
  constexpr auto BIGGER_CELL = CellIndex::Status::INVALID;
  real_t phi_2L(0.), phi_L(0.), phi_R(0.), phi_2R(0.);
  auto iCell_L_status = iCell.getNeighborStatus(-(dir==IX), -(dir==IY), -(dir==IZ), search_neighbor);
  auto iCell_R_status = iCell.getNeighborStatus((dir==IX), (dir==IY), (dir==IZ), search_neighbor);
  const bool compute_L = (BIGGER_CELL != iCell_L_status && !CellIndex::is_boundary(iCell_L_status));
  const bool compute_R = (BIGGER_CELL != iCell_R_status && !CellIndex::is_boundary(iCell_R_status));

  CellIndex iCell_2L, iCell_L, iCell_R, iCell_2R;
  CellIndex::Status iCell_2L_status, iCell_2R_status;
  bool compute_2L(0), compute_2R(0);
  using StatusFilter_t = CellIndex::StatusFilter<CellIndex::Status::SAME_SIZE, CellIndex::Status::LOCAL_TO_BLOCK>;

  if (compute_L)
  {
    iCell_L = iCell.getNeighbor<StatusFilter_t>(-(dir==IX), -(dir==IY), -(dir==IZ), search_neighbor, iCell_L_status);
    phi_L = Ufulltree.at(iCell_L, Iphi);
    iCell_2L_status = iCell.getNeighborStatus(-2*(dir==IX), -2*(dir==IY), -2*(dir==IZ), search_neighbor);
    compute_2L = (BIGGER_CELL != iCell_2L_status && !CellIndex::is_boundary(iCell_2L_status));
    if (compute_2L)
    {
      iCell_2L = iCell.getNeighbor<StatusFilter_t>(-2*(dir==IX), -2*(dir==IY), -2*(dir==IZ), search_neighbor, iCell_2L_status);
      phi_2L = Ufulltree.at(iCell_2L, Iphi);
    }
  }
  if (compute_R)
  {
    iCell_R = iCell.getNeighbor<StatusFilter_t>((dir==IX), (dir==IY), (dir==IZ), search_neighbor, iCell_R_status);
    phi_R = Ufulltree.at(iCell_R, Iphi);
    iCell_2R_status = iCell.getNeighborStatus(2*(dir==IX), 2*(dir==IY), 2*(dir==IZ), search_neighbor);
    compute_2R = (BIGGER_CELL != iCell_2R_status && !CellIndex::is_boundary(iCell_2R_status));
    if (compute_2R)
    {
      iCell_2R = iCell.getNeighbor<StatusFilter_t>(2*(dir==IX), 2*(dir==IY), 2*(dir==IZ), search_neighbor, iCell_2R_status);
      phi_2R = Ufulltree.at(iCell_2R, Iphi);
    }
  }

  if (compute_2L && compute_2R)
  {
    constexpr real_t f_2L = -1./12.;
    constexpr real_t f_L = 2./3.;
    constexpr real_t f_R = -2./3.;
    constexpr real_t f_2R = 1./12.;
    return f_2L * phi_2L + f_L * phi_L + f_R * phi_R + f_2R * phi_2R;
  }
  else if (compute_2L && compute_R)
  {
    phi_2R = CellIndex::is_boundary(iCell_2R_status) ? 0. : U.at(iCell_R, IP[dir]);
    constexpr real_t f_2L = -15./210.;
    constexpr real_t f_L = 126./210.;
    constexpr real_t f_C = 35./210.;
    constexpr real_t f_R = -1.;
    constexpr real_t f_2R = 64./210.;
    return f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R;
  }
  else if (compute_2L && !compute_R)
  {
    phi_R = CellIndex::is_boundary(iCell_R_status) ? 0. : phi_face;
    constexpr real_t f_2L = -1./10.;
    constexpr real_t f_L = 2./3.;
    constexpr real_t f_C = 0.5;
    constexpr real_t f_R = -16./15.;
    return f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R;
  }
  else if (compute_L && compute_2R)
  {
    phi_2L = CellIndex::is_boundary(iCell_2L_status) ? 0. : U.at(iCell_L, IP[dir]);
    constexpr real_t f_2L = -64./210.;
    constexpr real_t f_L = 1.;
    constexpr real_t f_C = -35./210.;
    constexpr real_t f_R = -126./210.;
    constexpr real_t f_2R = 15./210.;
    return f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R;
  }
  else // if (!compute_L && compute_2R)
  {
    phi_L = CellIndex::is_boundary(iCell_L_status) ? 0. : phi_face;
    constexpr real_t f_L = 16./15.;
    constexpr real_t f_C = -0.5;
    constexpr real_t f_R = -2./3.;
    constexpr real_t f_2R = 1./10.;
    return f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R;
  }
}

template<ComponentIndex3D dir, typename Array1_t, typename Array2_t>
KOKKOS_INLINE_FUNCTION
real_t gradient_7pt_kernel(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const real_t phi_C, const real_t phi_face, const ForeachCell::SearchMode_intermediates& search_neighbor)
{
  constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};
  constexpr auto BIGGER_CELL = CellIndex::Status::INVALID;
  real_t phi_3L(0.), phi_2L(0.), phi_L(0.), phi_R(0.), phi_2R(0.), phi_3R(0.);
  auto iCell_L_status = iCell.getNeighborStatus(-(dir==IX), -(dir==IY), -(dir==IZ), search_neighbor);
  auto iCell_R_status = iCell.getNeighborStatus((dir==IX), (dir==IY), (dir==IZ), search_neighbor);
  const bool compute_L = (BIGGER_CELL != iCell_L_status && !CellIndex::is_boundary(iCell_L_status));
  const bool compute_R = (BIGGER_CELL != iCell_R_status && !CellIndex::is_boundary(iCell_R_status));

  CellIndex iCell_3L, iCell_2L, iCell_L, iCell_R, iCell_2R, iCell_3R;
  CellIndex::Status iCell_3L_status, iCell_2L_status, iCell_2R_status, iCell_3R_status;
  bool compute_3L(0), compute_2L(0), compute_2R(0), compute_3R(0);
  using StatusFilter_t = CellIndex::StatusFilter<CellIndex::Status::SAME_SIZE, CellIndex::Status::LOCAL_TO_BLOCK>;
  if (compute_L)
  {
    iCell_L = iCell.getNeighbor<StatusFilter_t>(-(dir==IX), -(dir==IY), -(dir==IZ), search_neighbor, iCell_L_status);
    phi_L = Ufulltree.at(iCell_L, Iphi);
    iCell_2L_status = iCell.getNeighborStatus(-2*(dir==IX), -2*(dir==IY), -2*(dir==IZ), search_neighbor);
    compute_2L = (BIGGER_CELL != iCell_2L_status && !CellIndex::is_boundary(iCell_2L_status));
    if (compute_2L)
    {
      iCell_2L = iCell.getNeighbor<StatusFilter_t>(-2*(dir==IX), -2*(dir==IY), -2*(dir==IZ), search_neighbor, iCell_2L_status);
      phi_2L = Ufulltree.at(iCell_2L, Iphi);
      iCell_3L_status = iCell.getNeighborStatus(-3*(dir==IX), -3*(dir==IY), -3*(dir==IZ), search_neighbor);
      compute_3L = (BIGGER_CELL != iCell_3L_status && !CellIndex::is_boundary(iCell_3L_status));
      if (compute_3L)
      {
        iCell_3L = iCell.getNeighbor<StatusFilter_t>(-3*(dir==IX), -3*(dir==IY), -3*(dir==IZ), search_neighbor, iCell_3L_status);
        phi_3L = Ufulltree.at(iCell_3L, Iphi);
      }
    }
      
  }
  if (compute_R)
  {
    iCell_R = iCell.getNeighbor<StatusFilter_t>((dir==IX), (dir==IY), (dir==IZ), search_neighbor, iCell_R_status);
    phi_R = Ufulltree.at(iCell_R, Iphi);
    iCell_2R_status = iCell.getNeighborStatus(2*(dir==IX), 2*(dir==IY), 2*(dir==IZ), search_neighbor);
    compute_2R = (BIGGER_CELL != iCell_2R_status && !CellIndex::is_boundary(iCell_2R_status));
    if (compute_2R)
    {
      iCell_2R = iCell.getNeighbor<StatusFilter_t>(2*(dir==IX), 2*(dir==IY), 2*(dir==IZ), search_neighbor, iCell_2R_status);
      phi_2R = Ufulltree.at(iCell_2R, Iphi);
      iCell_3R_status = iCell.getNeighborStatus(3*(dir==IX), 3*(dir==IY), 3*(dir==IZ), search_neighbor);
      compute_3R = (BIGGER_CELL != iCell_3R_status && !CellIndex::is_boundary(iCell_3R_status));
      if (compute_3R)
      {
        iCell_3R = iCell.getNeighbor<StatusFilter_t>(3*(dir==IX), 3*(dir==IY), 3*(dir==IZ), search_neighbor, iCell_3R_status);
        phi_3R = Ufulltree.at(iCell_3R, Iphi);
      }
    }
  }

  if (compute_3L && compute_3R)
  {
    constexpr real_t f_3L = 1./60.;
    constexpr real_t f_2L = -9./60.;
    constexpr real_t f_L = 45./60.;
    constexpr real_t f_R = -45./60.;
    constexpr real_t f_2R = 9./60.;
    constexpr real_t f_3R = -1./60.;
    return f_3L * phi_3L + f_2L * phi_2L + f_L * phi_L + f_R * phi_R + f_2R * phi_2R + f_3R * phi_3R;
  }
  else if (compute_3L && compute_2R)
  {
    phi_3R = iCell_3R.is_boundary() ? 0. : U.at(iCell_2R, IP[dir]); 
    constexpr real_t f_3L = 210./13860.;
    constexpr real_t f_2L = -1925./13860.;
    constexpr real_t f_L = 9900./13860.;
    constexpr real_t f_C = 924./13860.;
    constexpr real_t f_R = -11550./13860.;
    constexpr real_t f_2R = 3465./13860.;
    constexpr real_t f_3R = -1024./13860.;
    return f_3L * phi_3L + f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R + f_3R * phi_3R;
  }
  else if (compute_3L && compute_R)
  {
    phi_2R = iCell_2R.is_boundary() ? 0. : U.at(iCell_R, IP[dir]);
    constexpr real_t f_3L = 35./1260.;
    constexpr real_t f_2L = -270./1260.;
    constexpr real_t f_L = 1134./1260.;
    constexpr real_t f_C = -210./1260.;
    constexpr real_t f_R = -945./1260.;
    constexpr real_t f_2R = 256./1260.;
    return f_3L * phi_3L + f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R;
  }
  else if (compute_3L && !compute_R)
  {
    phi_R = iCell_R.is_boundary() ? 0. : phi_face;
    constexpr real_t f_3L = 10./210.;
    constexpr real_t f_2L = -63./210.;
    constexpr real_t f_L = 1.;
    constexpr real_t f_C = 35./210.;
    constexpr real_t f_R = -192./210.;
    return f_3L * phi_3L + f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R;        
  }
  else if (compute_2L && compute_3R)
  {
    phi_3L = iCell_3L.is_boundary() ? 0. : U.at(iCell_2L, IP[dir]);
    constexpr real_t f_3L = 1024./13860.;
    constexpr real_t f_2L = -3465./13860.;
    constexpr real_t f_L = 11550./13860.;
    constexpr real_t f_C = -924./13860.;
    constexpr real_t f_R = -9900./13860.;
    constexpr real_t f_2R = 1925./13860.;
    constexpr real_t f_3R = -210./13860.;
    return f_3L * phi_3L + f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R + f_3R * phi_3R;        
  }
  else if (compute_L && compute_3R)
  {
    phi_2L = iCell_2L.is_boundary() ? 0. : U.at(iCell_L, IP[dir]);
    constexpr real_t f_2L = -256./1260.;
    constexpr real_t f_L = 945./1260.;
    constexpr real_t f_C = 210./1260.;
    constexpr real_t f_R = -1134./1260.;
    constexpr real_t f_2R = 270./1260.;
    constexpr real_t f_3R = -35./1260.;
    return f_2L * phi_2L + f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R + f_3R * phi_3R; 
  }
  else //if (!compute_L && compute_3R)
  {
    phi_L = iCell_L.is_boundary() ? 0. : phi_face;
    constexpr real_t f_L = 192./210.;
    constexpr real_t f_C = -35./210.;
    constexpr real_t f_R = -1.;
    constexpr real_t f_2R = 63./210.;
    constexpr real_t f_3R = -10./210.;
    return f_L * phi_L + f_C * phi_C + f_R * phi_R + f_2R * phi_2R + f_3R * phi_3R;
  }
}

void GravitySolver_multigrid::gradient_3pt()
{
  auto& U = pdata->U;
  const auto& Ufulltree = pdata->Ufulltree;
  const auto iter_space = U.getShape();
  const real_t xmin = pdata->xmin, ymin = pdata->ymin, zmin = pdata->zmin;
  const real_t xmax = pdata->xmax, ymax = pdata->ymax, zmax = pdata->zmax;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const Kokkos::Array<real_t, 3> inv_size = {
          (iter_space.bx)/(xmax-xmin), 
          (iter_space.by)/(ymax-ymin), 
          (iter_space.bz)/(zmax-zmin)
    };

  foreach_cell.foreach_cell("Gravity_mg::construct_force_field", iter_space, 
    KOKKOS_LAMBDA(const CellIndex& iCell)
  { 
    ForeachCell::SearchMode_intermediates search_neighbor(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::INVALID);
    const level_t level = lmesh.getLevel(iCell.iOct());
    const uint32_t nocts1d = 1u << level;
    const Kokkos::Array<real_t, 3> invh = {
          nocts1d * inv_size[IX], 
          nocts1d * inv_size[IY], 
          nocts1d * inv_size[IZ]
    };
    auto values = U.at(iCell, Iphi, Igx, Igy, Igz, Iphix, Iphiy, Iphiz);
    const real_t phi_C = dyablo_tuple_get<0>(values);
    real_t& gx = dyablo_tuple_get<1>(values);
    real_t& gy = dyablo_tuple_get<2>(values);
    real_t& gz = dyablo_tuple_get<3>(values);
    const real_t phix = dyablo_tuple_get<4>(values);
    const real_t phiy = dyablo_tuple_get<5>(values);
    const real_t phiz = dyablo_tuple_get<6>(values);
    real_t stencil_num(0);

    stencil_num = gradient_3pt_kernel<IX>(Ufulltree, iCell, phi_C, phix, search_neighbor);
    gx = stencil_num * invh[IX];
    stencil_num = gradient_3pt_kernel<IY>(Ufulltree, iCell, phi_C, phiy, search_neighbor);
    gy = stencil_num * invh[IY];
    stencil_num = gradient_3pt_kernel<IZ>(Ufulltree, iCell, phi_C, phiz, search_neighbor);
    gz = stencil_num * invh[IZ];
  });
}
/**
 * @brief Computes the five-point finite-difference gradient over the entire domain.
 */
void GravitySolver_multigrid::gradient_5pt()
{
  auto& U = pdata->U;
  const auto& Ufulltree = pdata->Ufulltree;
  const auto iter_space = U.getShape();
  const real_t xmin = pdata->xmin, ymin = pdata->ymin, zmin = pdata->zmin;
  const real_t xmax = pdata->xmax, ymax = pdata->ymax, zmax = pdata->zmax;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const Kokkos::Array<real_t, 3> inv_size = {
          (iter_space.bx)/(xmax-xmin), 
          (iter_space.by)/(ymax-ymin), 
          (iter_space.bz)/(zmax-zmin)
    };

  foreach_cell.foreach_cell("Gravity_mg::construct_force_field", iter_space, 
    KOKKOS_LAMBDA(const CellIndex& iCell)
  { 
    ForeachCell::SearchMode_intermediates search_neighbor(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::INVALID);
    const level_t level = lmesh.getLevel(iCell.iOct());
    const uint32_t nocts1d = 1u << level;
    const Kokkos::Array<real_t, 3> invh = {
          nocts1d * inv_size[IX], 
          nocts1d * inv_size[IY], 
          nocts1d * inv_size[IZ]
    };
    auto values = U.at(iCell, Iphi, Igx, Igy, Igz, Iphix, Iphiy, Iphiz);
    const real_t phi_C = dyablo_tuple_get<0>(values);
    real_t& gx = dyablo_tuple_get<1>(values);
    real_t& gy = dyablo_tuple_get<2>(values);
    real_t& gz = dyablo_tuple_get<3>(values);
    const real_t phix = dyablo_tuple_get<4>(values);
    const real_t phiy = dyablo_tuple_get<5>(values);
    const real_t phiz = dyablo_tuple_get<6>(values);
    real_t stencil_num(0);

    stencil_num = gradient_5pt_kernel<IX>(U, Ufulltree, iCell, phi_C, phix, search_neighbor);
    gx = stencil_num * invh[IX];
    stencil_num = gradient_5pt_kernel<IY>(U, Ufulltree, iCell, phi_C, phiy, search_neighbor);
    gy = stencil_num * invh[IY];
    stencil_num = gradient_5pt_kernel<IZ>(U, Ufulltree, iCell, phi_C, phiz, search_neighbor);
    gz = stencil_num * invh[IZ];
  });
}

/**
 * @brief Computes the seven-point finite-difference gradient over the entire domain.
 */

template<Stencil stencil, ComponentIndex3D dir, typename Array1_t, typename Array2_t>
KOKKOS_INLINE_FUNCTION
real_t gradient_kernel(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const real_t phi_C, const real_t phi_face, const ForeachCell::SearchMode_intermediates& search_neighbor)
{
  static_assert(stencil == Stencil::ThreePoint
              ||stencil == Stencil::FivePoint
              ||stencil == Stencil::SevenPoint, "stencil must be 3, 5 or 7 points");
  if constexpr (stencil == Stencil::ThreePoint)
    return gradient_3pt_kernel<dir>(U, Ufulltree, iCell, phi_C, phi_face, search_neighbor);
  else if constexpr (stencil == Stencil::FivePoint)
    return gradient_5pt_kernel<dir>(U, Ufulltree, iCell, phi_C, phi_face, search_neighbor);
  else //if constexpr (stencil == Stencil::SevenPoint)
    return gradient_7pt_kernel<dir>(U, Ufulltree, iCell, phi_C, phi_face, search_neighbor);
}

template<Stencil stencil> 
void GravitySolver_multigrid::gradient()
{
  auto& U = pdata->U;
  const auto& Ufulltree = pdata->Ufulltree;
  const auto iter_space = U.getShape();
  const real_t xmin = pdata->xmin, ymin = pdata->ymin, zmin = pdata->zmin;
  const real_t xmax = pdata->xmax, ymax = pdata->ymax, zmax = pdata->zmax;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const Kokkos::Array<real_t, 3> inv_size = {
          (iter_space.bx)/(xmax-xmin), 
          (iter_space.by)/(ymax-ymin), 
          (iter_space.bz)/(zmax-zmin)
    };

  foreach_cell.foreach_cell("Gravity_mg::construct_force_field", iter_space, 
    KOKKOS_LAMBDA(const CellIndex& iCell)
  { 
    ForeachCell::SearchMode_intermediates search_neighbor(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::INVALID);
    const level_t level = lmesh.getLevel(iCell.iOct());
    const uint32_t nocts1d = 1u << level;
    const Kokkos::Array<real_t, 3> invh = {
          nocts1d * inv_size[IX], 
          nocts1d * inv_size[IY], 
          nocts1d * inv_size[IZ]
    };
    auto values = U.at(iCell, Iphi, Igx, Igy, Igz, Iphix, Iphiy, Iphiz);
    const real_t phi_C = dyablo_tuple_get<0>(values);
    real_t& gx = dyablo_tuple_get<1>(values);
    real_t& gy = dyablo_tuple_get<2>(values);
    real_t& gz = dyablo_tuple_get<3>(values);
    const real_t phix = dyablo_tuple_get<4>(values);
    const real_t phiy = dyablo_tuple_get<5>(values);
    const real_t phiz = dyablo_tuple_get<6>(values);
    real_t stencil_num(0);

    stencil_num = gradient_kernel<stencil, IX>(U, Ufulltree, iCell, phi_C, phix, search_neighbor);
    gx = stencil_num * invh[IX];
    stencil_num = gradient_kernel<stencil, IY>(U, Ufulltree, iCell, phi_C, phiy, search_neighbor);
    gy = stencil_num * invh[IY];
    stencil_num = gradient_kernel<stencil, IZ>(U, Ufulltree, iCell, phi_C, phiz, search_neighbor);
    gz = stencil_num * invh[IZ];
  });
}

template<Stencil stencil, ComponentIndex3D dir>
void GravitySolver_multigrid::gradient()
{
  auto& U = pdata->U;
  const auto& Ufulltree = pdata->Ufulltree;
  const auto iter_space = U.getShape();
  const real_t xmin = pdata->xmin, ymin = pdata->ymin, zmin = pdata->zmin;
  const real_t xmax = pdata->xmax, ymax = pdata->ymax, zmax = pdata->zmax;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const real_t inv_size = (dir == IX) ? (iter_space.bx)/(xmax-xmin)
                        : (dir == IY) ? (iter_space.by)/(ymax-ymin)
                        : /*(dir == IZ) ?*/ (iter_space.bz)/(zmax-zmin);

  const std::string name = (dir == IX) ? "Force_x"
                         : (dir == IY) ? "Force_y"
                         : /*(dir == IZ) ?*/ "Force_z";
  foreach_cell.foreach_cell(name, iter_space, 
    KOKKOS_LAMBDA(const CellIndex& iCell)
  { 
    const level_t level = lmesh.getLevel(iCell.iOct());
    const uint32_t nocts1d = 1u << level;
    auto values = (dir == IX) ? U.at(iCell, Iphi, Igx, Iphix)
                : (dir == IY) ? U.at(iCell, Iphi, Igy, Iphiy)
                : /*(dir == IZ) ?*/ U.at(iCell, Iphi, Igz, Iphiz);
    const real_t phi_C = dyablo_tuple_get<0>(values);
    real_t& force = dyablo_tuple_get<1>(values);
    const real_t phi_face = dyablo_tuple_get<2>(values);
    ForeachCell::SearchMode_intermediates search_neighbor(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::INVALID);
    const real_t stencil_num = gradient_kernel<stencil, dir>(U, Ufulltree, iCell, phi_C, phi_face, search_neighbor);
    force = stencil_num * nocts1d * inv_size;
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
  const auto& U = pdata->U;
  auto& Ufulltree = pdata->Ufulltree;
  const auto iter_space = U.getShape();
  auto& amr_mesh = foreach_cell.get_amr_mesh();
  const MpiComm& mpi_comm = amr_mesh.getMpiComm();
  const LightOctree& lmesh = amr_mesh.getLightOctree();
  const int mpi_rank = mpi_comm.MPI_Comm_rank();
  const level_t level_coarse = amr_mesh.get_level_min();
  const level_t level_max = amr_mesh.get_level_max();

  // Compute rho mean
  real_t rho_mean = 0.;
  const real_t xmin(pdata->xmin), ymin(pdata->ymin), zmin(pdata->zmin);
  const real_t xmax(pdata->xmax), ymax(pdata->ymax), zmax(pdata->zmax);
  
  foreach_cell.reduce_cell("Compute rho_mean", iter_space,
    KOKKOS_LAMBDA(const CellIndex & iCell, real_t & update_rhomean)
  {
    const level_t level = lmesh.getLevel(iCell.iOct());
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
  const bool has_MPI = mpi_comm.MPI_Comm_size() > 1;
  if (has_MPI)
    mpi_comm.MPI_Allreduce( &rho_mean, &rho_mean, 1, MpiComm::MPI_Op_t::SUM );
  rho_mean /= Vtot;
  if (mpi_rank == 0) printf("rhomean = %.5e\n", rho_mean);

  const bool cosmo_run = pdata->cosmo_run;
  real_t aexp = 1.;
  if( cosmo_run )
    aexp = scalar_data.get<real_t>("aexp");
  const real_t four_Pi_G = Units::physical_to_supercomoving<decltype(Units::NEWTON_G())>(pdata->four_Pi_G_physical, aexp);

  // Compute rho on intermediate levels
  auto Urho = U_.getAccessor_fulltree({{"rho", 0}});
  // Apply restriction up to coarse level
  multigrid_utils::exchange_ghosts_at_level<Target::LEAVES_LOCAL>(Urho, level_max, ghost_comms, subset_levels, mpi_comm);
  constexpr bool without_mask_filter = false;
  for (level_t level = level_max - 1; level >= level_coarse; level--)
  {
    multigrid_utils::restriction_from_parents<Target::INTERMEDIATES_LOCAL, without_mask_filter>(foreach_cell, Ufulltree, level, iterationspace_levels, kokkos_array<int>(Irho), kokkos_array<int>(Irho));
    multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(Urho, level, ghost_comms, subset_levels, mpi_comm);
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
    auto values = Ufulltree.at(iCell, Irhs, Irho);
    real_t& rhs = dyablo_tuple_get<0>(values);
    const real_t rho = dyablo_tuple_get<1>(values);
    rhs = four_Pi_G*(rho - rho_mean);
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
{ //TODO: Write in another Theory.h file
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

  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level, iter_space);
  foreach_cell.foreach_cell("Initialise potential", iter_space_level,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    auto values = U.at(iCell, Isolution, Irhs);
    real_t& sol = dyablo_tuple_get<0>(values);
    const real_t rhs = dyablo_tuple_get<1>(values);
    sol = rhs * factor;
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
template <bool isCoarserOnLeft = true>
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
  const auto& amr_mesh = foreach_cell.get_amr_mesh();
  const MpiComm& mpi_comm = amr_mesh.getMpiComm();
  const int mpi_rank = mpi_comm.MPI_Comm_rank();
  const level_t level_coarse = amr_mesh.get_level_min();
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

  multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(U_, level_coarse, {"solution"}, ghost_comms, subset_levels, mpi_comm);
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
  const level_t level_coarse = amr_mesh.get_level_min();
  const level_t level_max = amr_mesh.get_level_max();  
  const LightOctree& lmesh = amr_mesh.getLightOctree();
  const int mpi_rank = amr_mesh.getMpiComm().MPI_Comm_rank();

  pdata->timers.get("Prepare Multigrid").start();

  DYABLO_ASSERT_KOKKOS_DEBUG( pdata->level_nompi > 0, "level_nompi should be positive" );  
  DYABLO_ASSERT_KOKKOS_DEBUG( pdata->mg_amr_level_range > 0, "AMR level range should be superior to zero" )

  // TODO: mask for leaves is not actually useful. Currently cannot have a field for intermediates and not for leaves
  U_.new_fields({"field", "solution", "rhs",  "res", "mask", "phix", "phiy", "phiz" });
  U_.new_intermediate_fields( {"rho","gphi", "field", "solution", "rhs", "res", "mask"} ); 
  const std::vector<UserData::FieldAccessor_FieldInfo> fields_info = {
    {"rho", Irho},
    {"gphi", Iphi},
    {"field", Ifield},
    {"solution", Isolution},
    {"rhs", Irhs},
    {"res", Iresidual},
    {"mask", Imask},
  };

  std::vector<UserData::FieldAccessor_FieldInfo> fields_info_leaves(fields_info);
  fields_info_leaves.push_back({"gx", Igx});
  fields_info_leaves.push_back({"gy", Igy});
  fields_info_leaves.push_back({"gz", Igz});
  fields_info_leaves.push_back({"phix", Iphix});
  fields_info_leaves.push_back({"phiy", Iphiy});
  fields_info_leaves.push_back({"phiz", Iphiz});

  UserData::FieldAccessor U = U_.getAccessor(fields_info_leaves);
  UserData::FieldAccessor_fulltree Ufulltree = U_.getAccessor_fulltree(fields_info);
  pdata->U = U;
  pdata->Ufulltree = Ufulltree;

  // Compute ghost communicators
  auto ghost_comms = multigrid_utils::make_ghost_comms(amr_mesh, U.getShape(), 1);
  
  Subset_levels subset_levels( lmesh, amr_mesh.get_level_max() );
  IterationSpace_levels iterationspace_levels( lmesh, amr_mesh.get_level_max() );


  initialise_rhs(U_, iterationspace_levels, ghost_comms, subset_levels, scalar_data);
  for (level_t level = level_coarse; level <= level_max; level++)
    multigrid_utils::copy_fields<Target::ALL>(foreach_cell, pdata->Ufulltree, level, iterationspace_levels, kokkos_array<int>(Iphi), kokkos_array<int>(Ifield));
  
  initialise_solution(U_, iterationspace_levels, ghost_comms, subset_levels, scalar_data);
  pdata->timers.get("Prepare Multigrid").stop();

  pdata->timers.get("Multigrid").start();
  Multigrid<GravitySolver_multigrid> mg(*this); // TODO: remove pdata in mg and pass arguments
  mg.solve(U_, iterationspace_levels, ghost_comms, subset_levels);
  pdata->timers.get("Multigrid").stop();
  // Update force field in U from potential
  for (level_t level = level_coarse; level <= level_max; level++)
    multigrid_utils::copy_fields<Target::ALL>(foreach_cell, Ufulltree, level, iterationspace_levels, kokkos_array<int>(Ifield), kokkos_array<int>(Iphi));

  if (mpi_rank == 0) printf("Now compute Force\n");

  //TODO: Check this
  const bool has_mpi = amr_mesh.getMpiComm().MPI_Comm_size() > 1;
  if (has_mpi)
  {
    GhostCommunicator_full_blocks ghost_comm_leaves_full(amr_mesh, U.getShape(), -1, false);
    GhostCommunicator_full_blocks ghost_comm_inter_full(amr_mesh, Ufulltree.getShape(), -1, true);
    auto Uexchange = U_.getAccessor_fulltree({{"gphi", 0}});
    ghost_comm_leaves_full.exchange_ghosts(Uexchange);
    ghost_comm_inter_full.exchange_ghosts(Uexchange);
  }

  pdata->timers.get("Force").start();
  gradient<Stencil::FivePoint>(); 
  gradient<Stencil::FivePoint,IX>();
  gradient<Stencil::FivePoint,IY>();
  gradient<Stencil::FivePoint,IZ>(); 
  pdata->timers.get("Force").stop();

  //FIXME: Keep fields between steps?
  for (std::string name : {"field", "solution", "rhs",  "res", "mask", "phix", "phiy", "phiz" })
    U_.delete_field(name);
    
  U_.clear_intermediates();
  pdata->U = UserData::FieldAccessor();
  pdata->Ufulltree = UserData::FieldAccessor_fulltree();


  if (mpi_rank == 0) printf("Out of multigrid\n");

  pdata->timers.get("GravitySolver_multigrid").stop();
}

}// namespace dyablo

FACTORY_REGISTER( dyablo::GravitySolverFactory, dyablo::GravitySolver_multigrid, "GravitySolver_multigrid" );
