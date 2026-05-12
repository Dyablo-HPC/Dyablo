#pragma once

#include <memory>

#include "kokkos_shared.h"
#include "amr/LightOctree.h"
#include "mpi/GhostCommunicator.h"
#include "gravity/GravitySolver_base.h"
#include "mpi/GhostCommunicator_Subset_levels.hpp"
#include "foreach_cell/IterationSpace_levels.hpp"
#include "foreach_cell/ForeachCell_utils.h"



namespace dyablo {

template <typename T, typename... Ts> 
KOKKOS_INLINE_FUNCTION
static constexpr Kokkos::Array<T, sizeof...(Ts)> kokkos_array(const Ts... vals) 
{
  return Kokkos::Array<T, sizeof...(Ts)>{static_cast<T>(vals)...};
}
enum KernelMode {
  UNIFORM,
  AMR,
  MASKED_UNIFORM,
  COUNT
};
enum class Target {
  LEAVES_LOCAL,
  INTERMEDIATES_LOCAL,
  LOCALS,
  LEAVES_GHOST,
  INTERMEDIATES_GHOST,
  GHOSTS,
  LEAVES,
  INTERMEDIATES,
  ALL,
};

template <Target target>
constexpr bool has_leaves_local()
{return (target == Target::LEAVES_LOCAL || target == Target::LOCALS || target == Target::LEAVES || target == Target::ALL);};
template <Target target>
constexpr bool has_intermediates_local()
{return (target == Target::INTERMEDIATES_LOCAL || target == Target::LOCALS || target == Target::INTERMEDIATES || target == Target::ALL);};

template <Target target>
constexpr bool has_leaves_ghost()
{return (target == Target::LEAVES_GHOST || target == Target::GHOSTS || target == Target::LEAVES || target == Target::ALL);};

template <Target target>
constexpr bool has_intermediates_ghost()
{return (target == Target::INTERMEDIATES_GHOST || target == Target::GHOSTS || target == Target::INTERMEDIATES || target == Target::ALL);};

enum class Cycle { V, F, W, COUNT }; // Add K later?
enum class MgGrid { COARSE, AMR, COUNT };
template<Cycle C>
struct CyclePolicy;
template<>
struct CyclePolicy<Cycle::V>
{
  static constexpr std::array<Cycle, 1> next = { Cycle::V };
};
template<>
struct CyclePolicy<Cycle::F>
{
  static constexpr std::array<Cycle, 2> next = { Cycle::F, Cycle::V };
};
template<>
struct CyclePolicy<Cycle::W>
{
  static constexpr std::array<Cycle, 2> next = { Cycle::W, Cycle::W };
};
struct TargetSelector 
{
    static constexpr Target fine    = Target::LOCALS;
    static constexpr Target coarser = Target::INTERMEDIATES_LOCAL;
};
template<MgGrid grid>
struct KernelSelector;
template<>
struct KernelSelector<MgGrid::COARSE> 
{
    static constexpr KernelMode fine   = KernelMode::UNIFORM;
    static constexpr KernelMode coarser = KernelMode::UNIFORM;
};
template<>
struct KernelSelector<MgGrid::AMR> 

{
    static constexpr KernelMode fine   = KernelMode::AMR;
    static constexpr KernelMode coarser = KernelMode::MASKED_UNIFORM;
};
enum VarIndex_MG
{
  Irho, Igx, Igy, Igz, Iphi,
  Ifield, Isolution, Irhs, Iresidual, Imask, Iphix, Iphiy, Iphiz,
};

struct GhostCommPair {
  GhostCommunicator leaves;
  GhostCommunicator intermediates;
};

using level_t = uint8_t;
using Shape_t = UserData::FieldView_t::Shape_t;
using CellIndex = typename ForeachCell::CellIndex;
using UniformIndices_t = Kokkos::Array<size_t, 3>;
using UniformOffset_t = Kokkos::Array<int, 3>;

enum VarIndex_uniform{Sol,Res,Rhs,Mask,COUNT_uniform};

class UniformGrid {
public: //TODO: Add non-periodic BCs
  static constexpr int level_min = 2; // Minimum supported level
  UniformGrid() = default;
  UniformGrid(const level_t level_coarse, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t xmin, const real_t xmax, const real_t ymin, const real_t ymax, const real_t zmin, const real_t zmax)
   : xmin(xmin), xmax(xmax), ymin(ymin), ymax(ymax), zmin(zmin), zmax(zmax)
  {
    const uint32_t bx = iter_space.bx;
    DYABLO_ASSERT_HOST_DEBUG( bx % 2 == 0, "bx should be even" );
    DYABLO_ASSERT_HOST_DEBUG( bx == iter_space.by, "bx should be equal to by" );
    DYABLO_ASSERT_HOST_DEBUG( bx == iter_space.bz, "bx should be equal to bz" );
    this->level_max = level_coarse + Kokkos::log2( bx ) - 1;
    DYABLO_ASSERT_HOST_DEBUG( level_max >= 2, "Max level of Uniform grid cannot be smaller than 2." );
    std::vector<Kokkos::View<real_t****>> uniform_grids(this->level_max + 1); // TODO: Use one static dimension?
    for (level_t level = 0; level <= level_max; level++)
    {
      const uint32_t nCells_1d = 1 << level;
      uniform_grids[level] = Kokkos::View<real_t****>( "cell_fields", nCells_1d, nCells_1d, nCells_1d, VarIndex_uniform::COUNT_uniform );
    }
    this->uniform_grids = uniform_grids;
    this->boundarycondition = boundarycondition;
    this->xmin = xmin;
    this->xmax = xmax;
    this->ymin = ymin;
    this->ymax = ymax;
    this->zmin = zmin;
    this->zmax = zmax;
  };
  ~UniformGrid() = default;

  template<KernelMode kernel_mode>
  void V_cycle(const uint32_t Npre, const uint32_t Npost, const int level_diff = -1)
  {
    if constexpr (kernel_mode == KernelMode::UNIFORM)
      V_cycle_flat<kernel_mode>(Npre, Npost, this->level_max, this->level_min);
    else if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
    {
      const level_t level_min = std::max(this->level_min, this->level_max - level_diff + 1);
      V_cycle_flat<kernel_mode>(Npre, Npost, this->level_max, level_min);
    }
    else
      static_assert(kernel_mode == KernelMode::AMR, "UniformGrid V cycles should be used with 'UNIFORM' or 'MASKED_UNIFORM' modes");
  };

  template<KernelMode kernel_mode>
  void V_cycle_impl(const uint32_t Npre, const uint32_t Npost, const level_t level, const level_t level_min)
  {
    DYABLO_ASSERT_HOST_RELEASE( level >= this->level_min, "Cell level must be at least "+std::to_string(level_min)+" to enter a V cycle" );
    constexpr bool mask_filter = (kernel_mode == KernelMode::MASKED_UNIFORM);

    if (level == level_min)
    {
      initialise_lhs_from_rhs(level);
      smoothing<kernel_mode>(level, Npre);
    }
    else
    {
      initialise_lhs_from_rhs(level);
      smoothing<kernel_mode>(level, Npre);
      residual<kernel_mode>(level);
      restriction<mask_filter, Rhs, Res>(level - 1);
      V_cycle_impl<kernel_mode>(Npre, Npost, level - 1, level_min);
      prolongation<mask_filter>(level);
      smoothing<kernel_mode>(level, Npost);
    }
  };

  template<KernelMode kernel_mode>
  void V_cycle_flat(const uint32_t Npre, const uint32_t Npost, const level_t level_max, const level_t level_min)
  {
    DYABLO_ASSERT_HOST_RELEASE( level_max >= this->level_min, "Cell level must be at least "+std::to_string(level_min)+" to enter a V cycle" );
    constexpr bool mask_filter = (kernel_mode == KernelMode::MASKED_UNIFORM);

    // Fine to coarse sweep
    for (level_t level = level_max; level > level_min; level--)
    {
      initialise_lhs_from_rhs(level);
      smoothing<kernel_mode>(level, Npre);
      residual<kernel_mode>(level);
      restriction<mask_filter, Rhs, Res>(level - 1);
    } 

    // Compute coarsest solve
    initialise_lhs_from_rhs(level_min);
    smoothing<kernel_mode>(level_min, Npre);

    // Coarse to fine sweep
    for (level_t level = level_min + 1; level <= level_max; level++)
    {
      prolongation<mask_filter>(level);
      smoothing<kernel_mode>(level, Npost);
    }
  };

  Kokkos::View<real_t****> at_level(level_t level) const
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    return this->uniform_grids[level];
  }

  template <typename Integer_t, typename Real_t, size_t N>
  void fill_fields(const level_t level, const Kokkos::Array<Integer_t, N>& iFields, const Kokkos::Array<Real_t, N>& values)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    auto grid = this->uniform_grids[level];
    const size_t ncells_1d = grid.extent(0);
    Kokkos::parallel_for("Fill field", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {ncells_1d, ncells_1d, ncells_1d}),
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      for (size_t n(0); n < N; n++)
        grid(i, j, k, iFields[n]) = values[n];
    });
  }

  template <KernelMode kernel_mode>
  void smoothing(const level_t level, const uint32_t Niter)
  {
    DYABLO_ASSERT_HOST_DEBUG( Niter != 0, "Niter should not be equal to zero" );  
    for (uint32_t iter = 0; iter < Niter; iter++)
      gauss_seidel<kernel_mode>(level);
  }

  template <KernelMode kernel_mode>
  void operator_stencil(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    auto grid = this->uniform_grids[level];
    const size_t N = grid.extent(0);
    const Kokkos::Array<real_t, 3> size = {
        (this->xmax-this->xmin)/N, 
        (this->ymax-this->ymin)/N, 
        (this->zmax-this->zmin)/N
    };
    const Kokkos::Array<BoundaryConditionType, 3> boundarycondition = this->boundarycondition;
    Kokkos::parallel_for("Operator", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N, N, N}),
      KOKKOS_CLASS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      grid(i, j, k, Res) = operator_kernel<kernel_mode>(grid, {i, j, k}, N, size, boundarycondition);
    });
  }

  template <KernelMode kernel_mode>
  void residual(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    auto grid = this->uniform_grids[level];
    const size_t N = grid.extent(0);
    const Kokkos::Array<real_t, 3> size = {
        (this->xmax-this->xmin)/N, 
        (this->ymax-this->ymin)/N, 
        (this->zmax-this->zmin)/N
    };
    const Kokkos::Array<BoundaryConditionType, 3> boundarycondition = this->boundarycondition;
    Kokkos::parallel_for("Residual", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N, N, N}),
      KOKKOS_CLASS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      residual_kernel<kernel_mode>(grid, {i, j, k}, N, size, boundarycondition);
    });
  }

  template <KernelMode kernel_mode>
  KOKKOS_INLINE_FUNCTION
  void residual_kernel(Kokkos::View<real_t****> grid, const Kokkos::Array<size_t, 3>& indices, const size_t ncells_1d, const Kokkos::Array<real_t, 3>& size,const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition) const
  {
    real_t mask(0.);
    const size_t i = indices[IX];
    const size_t j = indices[IY];
    const size_t k = indices[IZ];
    if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
    {
      mask = grid(i, j, k, Mask);
      if (mask <= 0.) return;
    }
    const real_t operator_value = operator_kernel<kernel_mode>(grid, indices, ncells_1d, size, boundarycondition, mask);
    grid(i, j, k, Res) = grid(i, j, k, Rhs) - operator_value;
  }

  void initialise_lhs_from_rhs(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    auto grid = this->uniform_grids[level];
    const size_t N = grid.extent(0);
    const Kokkos::Array<real_t, 3> size = {
        (this->xmax-this->xmin)/N, 
        (this->ymax-this->ymin)/N, 
        (this->zmax-this->zmin)/N
    };
    const real_t factor = - 1.0 / (2.0 / (size[IX]*size[IX]) + 2.0 / (size[IY]*size[IY]) + 2.0 / (size[IZ]*size[IZ]));
    Kokkos::parallel_for("Initialise LHS", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N, N, N}),
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      grid(i, j, k, Sol) = factor * grid(i, j, k, Rhs);
    });
  }

  real_t truncation_norm(const level_t level)
  {
    real_t truncation_sqr(0.);
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    const auto grid = this->uniform_grids[level];
    const size_t N = grid.extent(0);

    Kokkos::parallel_reduce("Compute truncation norm", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N, N, N}),
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t k, real_t & update_truncation_sqr)
    { 
      const real_t truncation_tmp = grid(i, j, k, Rhs) - grid(i, j, k, Res);
      update_truncation_sqr += truncation_tmp * truncation_tmp;
    }, Kokkos::Sum<real_t>(truncation_sqr));

    return Kokkos::sqrt(truncation_sqr);
  }

  template<VarIndex_uniform var_index>
  real_t L2_norm(const level_t level)
  {
    real_t tmp_sqr(0.);
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    const auto grid = this->uniform_grids[level];
    const size_t N = grid.extent(0);

    Kokkos::parallel_reduce("Compute Residual norm", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N, N, N}),
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t k, real_t & update_tmp_sqr)
    { 
      const real_t tmp = grid(i, j, k, var_index);
      update_tmp_sqr += tmp * tmp;
    }, Kokkos::Sum<real_t>(tmp_sqr));

    return Kokkos::sqrt(tmp_sqr);
  }

  template<bool mask_filter, VarIndex_uniform Iparent, VarIndex_uniform Ichildren>
  KOKKOS_INLINE_FUNCTION
  void restriction_kernel(Kokkos::View<real_t****> grid_coarse, 
    const Kokkos::View<real_t****> grid_fine, const size_t i, const size_t j, const size_t k) const
  {
    if constexpr (mask_filter)
    {
      const real_t mask = grid_coarse(i, j, k, Mask);
      if (mask <= 0) return;
    }
    
    constexpr real_t inv_ns = 1./8.;

    // Find children indices
    const size_t kk = 2*k;
    const size_t jj = 2*j;
    const size_t ii = 2*i;
    real_t result(0);
    for (int dk = 0; dk <= 1; dk++)
    for (int dj = 0; dj <= 1; dj++)
    for (int di = 0; di <= 1; di++)
    {
      const size_t ic = ii + di;
      const size_t jc = jj + dj;
      const size_t kc = kk + dk;

      if constexpr (mask_filter)
      {
        const real_t mask = grid_fine(ic, jc, kc, Mask);
        if (mask <= 0) continue;
      }

      result += grid_fine(ic, jc, kc, Ichildren);
    }

    grid_coarse(i, j, k, Iparent) = result * inv_ns;
  }

  template<bool mask_filter, VarIndex_uniform Iparent, VarIndex_uniform Ichildren>
  void restriction(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( (level+1) <= level_max, "Requesting uniform grid fields at level "+std::to_string(level+1)+" but max level is "+std::to_string(level_max) );
    const auto grid_fine = this->uniform_grids[level+1];
    auto grid_coarse = this->uniform_grids[level];
    const size_t N = grid_coarse.extent(0);
    Kokkos::parallel_for("Restriction", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N, N, N}),
      KOKKOS_CLASS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      restriction_kernel<mask_filter, Iparent, Ichildren>(grid_coarse, grid_fine, i, j, k);
    });
  }

  template<bool mask_filter>
  KOKKOS_INLINE_FUNCTION
  real_t prolongation_kernel(const Kokkos::View<real_t****> grid_parent, const UniformIndices_t& child_lc, const size_t ncells_1d, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition) const
  {
    const size_t k = child_lc[IZ] >> 1;
    const size_t j = child_lc[IY] >> 1;
    const size_t i = child_lc[IX] >> 1;

    const int8_t shift_x = 2 * (child_lc[IX] % 2) - 1;
    const int8_t shift_y = 2 * (child_lc[IY] % 2) - 1;
    const int8_t shift_z = 2 * (child_lc[IZ] % 2) - 1;

    // TODO: Do something smarter, as we know the neighbours given child_lc

    size_t in = i + shift_x;
    in = (i == 0 && shift_x == -1) ? ncells_1d - 1 : (in == ncells_1d) ? 0 : in;
    size_t jn = j + shift_y;
    jn = (j == 0 && shift_y == -1) ? ncells_1d - 1 : (jn == ncells_1d) ? 0 : jn;
    size_t kn = k + shift_z;
    kn = (k == 0 && shift_z == -1) ? ncells_1d - 1 : (kn == ncells_1d) ? 0 : kn;

    real_t result(0);
    constexpr real_t f0 = 27./64.;
    constexpr real_t f1 = 9./64.;
    constexpr real_t f2 = 3./64.;
    constexpr real_t f3 = 1./64.;
    if constexpr (mask_filter)
    {
      real_t mask = grid_parent(i, j, k, Mask);
      if (mask > 0) result += f0*grid_parent(i, j, k, Sol); 
      mask = grid_parent(in, j, k, Mask);
      if (mask > 0) result += f1*grid_parent(in, j, k, Sol); 
      mask = grid_parent(i, jn, k, Mask);
      if (mask > 0) result += f1*grid_parent(i, jn, k, Sol); 
      mask = grid_parent(in, jn, k, Mask);
      if (mask > 0) result += f2*grid_parent(in, jn, k, Sol); 
      mask = grid_parent(i, j, kn, Mask);
      if (mask > 0) result += f1*grid_parent(i, j, kn, Sol); 
      mask = grid_parent(in, j, kn, Mask);
      if (mask > 0) result += f2*grid_parent(in, j, kn, Sol); 
      mask = grid_parent(i, jn, kn, Mask);
      if (mask > 0) result += f2*grid_parent(i, jn, kn, Sol); 
      mask = grid_parent(in, jn, kn, Mask);
      if (mask > 0) result += f3*grid_parent(in, jn, kn, Sol); 
    }
    else
    {
      result = (f0*grid_parent(i, j, k, Sol)  + f1*grid_parent(in, j, k, Sol) 
              + f1*grid_parent(i, jn, k, Sol) + f2*grid_parent(in, jn, k, Sol) 
              + f1*grid_parent(i, j, kn, Sol) + f2*grid_parent(in, j, kn, Sol) 
              + f2*grid_parent(i, jn, kn, Sol)+ f3*grid_parent(in, jn, kn, Sol)); 
    }
    return result;
  };

  template<bool mask_filter>
  KOKKOS_INLINE_FUNCTION
  void prolongation_full_kernel(const Kokkos::View<real_t****> grid_coarse, 
    Kokkos::View<real_t****> grid_fine, const size_t nbCells_1d_parent, 
    const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition,
    const size_t i, const size_t j, const size_t k) const
  {
    if constexpr(mask_filter)
    {
      const real_t mask = grid_fine(i, j, k, Mask);
      if (mask <= 0) return;
    }
    grid_fine(i, j, k, Sol) += prolongation_kernel<mask_filter>(grid_coarse, {i, j, k}, nbCells_1d_parent, boundarycondition);
  }

  template<bool mask_filter>
  void prolongation(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    auto grid_fine = this->uniform_grids[level];
    const auto grid_coarse = this->uniform_grids[level-1];
    const size_t N = grid_fine.extent(0);
    const size_t nbCells_1d_parent = grid_coarse.extent(0);
    const Kokkos::Array<BoundaryConditionType, 3> boundarycondition = this->boundarycondition;
    Kokkos::parallel_for("Prolongation", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N, N, N}),
      KOKKOS_CLASS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      prolongation_full_kernel<mask_filter>(grid_coarse, grid_fine, nbCells_1d_parent, boundarycondition, i, j, k);
    });
  }

  template<KernelMode kernel_mode, bool is_red>
  void gauss_seidel_colour(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    auto grid = this->uniform_grids[level];
    const size_t N = grid.extent(0);
    const Kokkos::Array<real_t, 3> size = {
        (this->xmax-this->xmin)/N, 
        (this->ymax-this->ymin)/N, 
        (this->zmax-this->zmin)/N
    };
    const Kokkos::Array<BoundaryConditionType, 3> boundarycondition = this->boundarycondition;
    Kokkos::parallel_for("Gauss-Seidel", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N/2, N, N}),
      KOKKOS_CLASS_LAMBDA(size_t i, const size_t j, const size_t k)
    { 
      i *= 2;
      if constexpr (is_red)
      {
        i += ((i + j + k) % 2) == 0;
      }
      else
      {
        i += (i + j + k) % 2;
      }
      relax_kernel<kernel_mode>(grid, {i,j,k}, N, size, boundarycondition);
    });
  };

  level_t get_level_max() const { return this->level_max; };
private:
  std::vector<Kokkos::View<real_t****>> uniform_grids;
  Kokkos::Array<BoundaryConditionType, 3> boundarycondition;
  real_t xmin, xmax, ymin, ymax, zmin, zmax;
  level_t level_max; // Max cell level
  // TODO: Find a way to connect the stencils to the theory implementation 
  // without having to rewrite them for each implementation. 
  // Maybe by having a stencil provider in the theory implementation that can be called in the kernels?
  KOKKOS_INLINE_FUNCTION 
  constexpr Kokkos::Array<real_t,3> uniform_stencil_coeff() const
  {
    return Kokkos::Array<real_t,3>{1.0, -2.0, 1.0};
  };
  KOKKOS_INLINE_FUNCTION
  const Kokkos::Array<real_t,3> asymmetric_stencil_coeff(const real_t& a, const real_t& b) const
  {
    return Kokkos::Array<real_t,3>{ 2.0 / (a * (a + b)), 
                                    -2.0 / (a * b),
                                    2.0 / (b * (a + b))};
  };


  KOKKOS_INLINE_FUNCTION
  void stencil_kernel_uniform(const Kokkos::View<real_t****> grid, const UniformIndices_t&  index_L, const UniformIndices_t& index_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R) const
  {
    const auto coeff = uniform_stencil_coeff();
    f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
    phi_L = grid(index_L[IX], index_L[IY], index_L[IZ], Sol);
    phi_R = grid(index_R[IX], index_R[IY], index_R[IZ], Sol);
  }
  KOKKOS_INLINE_FUNCTION
  void stencil_kernel_masked_uniform(const Kokkos::View<real_t****> grid, const UniformIndices_t& index_L, const UniformIndices_t& index_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R, const real_t mask) const
  {
    real_t a(1.), b(1.);
    const real_t neighbor_mask_L = grid(index_L[IX], index_L[IY], index_L[IZ], Mask);
    const real_t neighbor_mask_R = grid(index_R[IX], index_R[IY], index_R[IZ], Mask);
    if (neighbor_mask_L <= 0.) 
    {
      a = mask / (mask - neighbor_mask_L);
      phi_L = 0.0;
    } //else if (neighbor_mask_L < 1) a = 1;  // First-order reconstruction 
    else 
    {
      a = 1.0;
      phi_L = grid(index_L[IX], index_L[IY], index_L[IZ], Sol);
    }
    if (neighbor_mask_R <= 0.) 
    {
      b = mask / (mask - neighbor_mask_R);
      phi_R = 0.0;
    } //else if (neighbor_mask_R < 1) b = 1;  // First-order reconstruction 
    else 
    {
      b = 1.0;
      phi_R = grid(index_R[IX], index_R[IY], index_R[IZ], Sol);
    }
    const auto coeff = asymmetric_stencil_coeff(a, b);
    f_L = coeff[IX]; f_C = coeff[IY]; f_R = coeff[IZ];
  }

  template <KernelMode kernel_mode>
  KOKKOS_INLINE_FUNCTION
  void stencil_kernel(const Kokkos::View<real_t****> grid, const UniformIndices_t& indices, const size_t ncells_1d, ComponentIndex3D dir, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask) const
  {

    static_assert((kernel_mode == KernelMode::UNIFORM) | (kernel_mode == KernelMode::MASKED_UNIFORM), "Stencil kernel on uniform grid should be 'UNIFORM' or 'MASKED_UNIFORM'");

    UniformIndices_t indices_L = indices;
    UniformIndices_t indices_R = indices;
    indices_L[dir] = (indices[dir] == 0) ? ncells_1d - 1 : indices[dir] - 1; // Periodic BC for index calculation, value will be set to zero later if absorbing BC
    indices_R[dir] = (indices[dir] == ncells_1d - 1) ? 0 : indices[dir] + 1; // Periodic BC for index calculation, value will be set to zero later if absorbing BC

    if constexpr (kernel_mode == KernelMode::UNIFORM)
    { 
      stencil_kernel_uniform(grid, indices_L, indices_R, phi_L, phi_R, f_L, f_C, f_R);
    }
    else if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
    {
      stencil_kernel_masked_uniform(grid, indices_L, indices_R, phi_L, phi_R, f_L, f_C, f_R, mask);
    }

    //if ( ( BC_ABSORBING == boundarycondition[dir] && static_cast<int>(indices[dir] + offset[dir]) < 0) ) phi_L = 0;
    //if ( ( BC_ABSORBING == boundarycondition[dir] && (indices[dir] + offset[dir]) >= ncells_1d) ) phi_R = 0;
  }

  template <KernelMode kernel_mode>
  KOKKOS_INLINE_FUNCTION
  real_t operator_kernel(const Kokkos::View<real_t****> grid, const UniformIndices_t& indices, const size_t ncells_1d, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask = 0) const
  {
    real_t result(0.);
    const real_t phi_C = grid(indices[IX], indices[IY], indices[IZ], Sol);
    for ( ComponentIndex3D dir : {IX,IY,IZ} )
    {
      real_t phi_L(0.), phi_R(0.), f_L(0.), f_C(0.), f_R(0.);
      stencil_kernel<kernel_mode>(grid, indices, ncells_1d, dir, phi_L, phi_R, f_L, f_C, f_R, boundarycondition, mask);
      const real_t invh2 = 1.0 / (size[dir] * size[dir]);
      result += (f_L*phi_L + f_C*phi_C + f_R*phi_R) * invh2;
    }
    return result;
  }

  template <KernelMode kernel_mode>
  KOKKOS_INLINE_FUNCTION
  real_t update_kernel(const Kokkos::View<real_t****> grid, const UniformIndices_t& indices, const size_t ncells_1d, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask) const
  {
    real_t neighbors(0.), stencil_diag_coeff(0.);
    for ( ComponentIndex3D dir : {IX,IY,IZ} )
    {
      real_t phi_L(0.), phi_R(0.), f_L(0.), f_C(0.), f_R(0.);
      stencil_kernel<kernel_mode>(grid, indices, ncells_1d, dir, phi_L, phi_R, f_L, f_C, f_R, boundarycondition, mask);
      const real_t invh2 = 1.0 / (size[dir] * size[dir]);
      neighbors += (f_L*phi_L + f_R*phi_R) * invh2;
      stencil_diag_coeff += f_C * invh2;
    }
    const real_t rhs = grid(indices[IX], indices[IY], indices[IZ], Rhs);
    return (rhs - neighbors) / stencil_diag_coeff;
  }

  template <KernelMode kernel_mode>
  KOKKOS_INLINE_FUNCTION
  void relax_kernel(Kokkos::View<real_t****> grid, const UniformIndices_t& indices, const size_t ncells_1d, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition) const
  {
    constexpr real_t w_relax(1.25);

    real_t mask(0);
    if constexpr (KernelMode::MASKED_UNIFORM == kernel_mode)
    {
      mask = grid(indices[IX], indices[IY], indices[IZ], Mask);
      if (mask <= 0.) return;
    }
    
    const real_t solution_update = update_kernel<kernel_mode>(grid, indices, ncells_1d, size, boundarycondition, mask);
    real_t& solution = grid(indices[IX], indices[IY], indices[IZ], Sol);
    const real_t solution_diff = solution_update - solution;
    solution += w_relax * solution_diff;
  }


  template <KernelMode kernel_mode>
  void gauss_seidel(const level_t level)
  {
    constexpr bool is_red = true;
    constexpr bool is_black = false;
    gauss_seidel_colour<kernel_mode, is_red>(level);
    gauss_seidel_colour<kernel_mode, is_black>(level);
  }
};

/**
 * @brief Class defining the multigrid scheme 
 */
template<class Theory_impl>
class Multigrid {
public: 
  using level_t = uint8_t;
  using Shape_t = UserData::FieldView_t::Shape_t;
  using Data = typename Theory_impl::Data;
  Multigrid() = default;
  Multigrid(Theory_impl& theory) : m_theory(theory)
  {pdata = theory.pdata;};
  ~Multigrid() = default;
  // Multigrid 
  void solve(UserData& U_, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template <KernelMode kernel_mode> void V_cycle_uniform(UserData& U_, UniformGrid& uniform_grid, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels, const int level_diff = 0);
  void V_cycle_amr(UserData& U_, UniformGrid& uniform_grid, const level_t level, const level_t coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template<MgGrid grid, Cycle cycle> void mg_cycle(UserData& U_, UniformGrid& uniform_grid, const level_t level, const level_t coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template<MgGrid grid, Cycle cycle, KernelMode kernel_mode, Target target> void mg_cycle_kernel(UserData& U_, UniformGrid& uniform_grid, const level_t level, const level_t coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template<MgGrid grid, Cycle cycle, KernelMode kernel_mode, Target target, std::size_t... Is> void mg_cycle_impl(UserData& U_, UniformGrid& uniform_grid, const level_t level, const level_t coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels, std::index_sequence<Is...>);
  template<std::size_t I, MgGrid grid, Cycle cycle, KernelMode kernel_mode, Target target> void mg_cycle_pass(UserData& U_, UniformGrid& uniform_grid, const level_t level, const level_t coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template<MgGrid grid, KernelMode kernel_mode, Target target, typename RecurseFn> void mg_descent(UserData& U_, UniformGrid& uniform_grid, const level_t level, const level_t coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels, RecurseFn&& recurse);
  template<Target target, bool mask_filter> void Prolongation_correction(UserData& U_, const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template<VarIndex var_index> real_t L2_norm(const level_t level, IterationSpace_levels& iterationspace_levels);
  real_t truncation_norm(const level_t level, IterationSpace_levels& iterationspace_levels);
  bool check_parents();
  bool check_neighbors();
  template <Target target, bool mask_filter> void prolongation_from_uniform_grid(UniformGrid& uniform_grids, IterationSpace_levels& iterationspace_levels);
  template <bool mask_filter, size_t N> void restrict_to_uniform_grid(UniformGrid& uniform_grids, IterationSpace_levels& iterationspace_levels, const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children);
  template <KernelMode kernel_mode> void smoothing(UserData& U_, const uint32_t nIterations, const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);                 
  template <KernelMode kernel_mode> void operator_stencil(const level_t level, IterationSpace_levels& iterationspace_levels);
  template <KernelMode kernel_mode> void residual(const level_t level, IterationSpace_levels& iterationspace_levels); 
  template <KernelMode kernel_mode> void gauss_seidel(UserData& U_, const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template <KernelMode kernel_mode, bool is_red> void gauss_seidel_color(const level_t level, IterationSpace_levels& iterationspace_levels);
  template <KernelMode kernel_mode, typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static void relax_kernel(Array1_t& U, const Array2_t& Ufulltree, const ForeachCell::CellIndex& iCell, const LightOctree& lmesh, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition); 
  template <KernelMode kernel_mode, typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static real_t update_kernel(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const LightOctree& lmesh, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask = 0.);
  template <KernelMode kernel_mode, typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static real_t operator_kernel(const Array1_t& U, const Array2_t& Ufulltree, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const LightOctree& lmesh, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask = 0.); 
  template <KernelMode kernel_mode, typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static void stencil_kernel(const Array1_t& U, const Array2_t& Ufulltree, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R, const ForeachCell::CellIndex& iCell, const LightOctree& lmesh, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const ComponentIndex3D dir, const real_t mask = 0.); 
  template <typename Array_t> KOKKOS_INLINE_FUNCTION static void stencil_kernel_uniform(const Array_t& Ufulltree, const CellIndex& iCell_L, const CellIndex& iCell_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R); 
  template <typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static void stencil_kernel_amr(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const CellIndex& iCell_L, const CellIndex& iCell_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R, const ComponentIndex3D dir); 
  template <typename Array_t> KOKKOS_INLINE_FUNCTION static void stencil_kernel_masked_uniform(const Array_t& Ufulltree, const real_t mask, const CellIndex& iCell_L, const CellIndex& iCell_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R); 


  void compute_mask(UserData& U_, UniformGrid& uniform_grids, const level_t level_min, const level_t level_max, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  void compute_coarse_fine_transition(level_t level, IterationSpace_levels& iterationspace_levels);

private:
  Theory_impl& m_theory;
  std::shared_ptr<Data> pdata;
};

namespace multigrid_utils {

/**
* @brief Perform restriction from fine to coarse grid levels in the multigrid hierarchy.
*
* Transfers data from child (fine) cells to their parent (coarse) cells by averaging and
* accumulating contributions. The restriction is applied over the specified level range.
*
* Operates on leaf, intermediate, or both cell types depending on the `target` template parameter.
* Only non-ghost cells are processed.
*
* @tparam target Target cell type(s) for restriction (LEAVES, INTERMEDIATES, or BOTH).
* @tparam Array Type of the data container (e.g., Kokkos view or field accessor).
* @tparam Integer_t Integer type for field indices.
* @tparam N Number of field components to restrict.
* @param foreach_cell ForeachCell utility for parallel iteration over octants.
* @param U Field array for leaf-level data.
* @param level_stop Coarsest grid level (restriction target).
* @param level_start Finest grid level (restriction source).
* @param iFields_children Indices of fine-level fields to restrict from.
* @param iFields_parents Indices of coarse-level fields to restrict to.
*/
template< bool mask_filter, typename Array, size_t N >
KOKKOS_INLINE_FUNCTION
void restriction_from_parents_kernel(Array& U, const CellIndex& iCell, const LightOctree& lmesh, const int ndim,
  const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children) 
{
  if constexpr (mask_filter)
  {
    const real_t mask = U.at(iCell, Imask);
    if (mask <= 0.) return;
  }

  Kokkos::Array<real_t, N> tmp;
  for (size_t i = 0; i < N; i++)
    tmp[i] = 0;
  ForeachCell::SearchMode_intermediates search_neighbor_intermediate(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::ASSERT);
  ForeachCell::CellIndex iCell_c0 = iCell.getChildren(lmesh);
  int ns = foreach_sibling( ndim, iCell_c0, search_neighbor_intermediate,
    [&]( const ForeachCell::CellIndex& iCell_c )
  {
    if constexpr (mask_filter)
    {
      const real_t mask_c = U.at(iCell_c, Imask);
      if (mask_c <= 0.) return;
    }
    for (size_t i(0); i < N; i++)
      tmp[i] += U.at(iCell_c, iFields_children[i]);
  });

  for (size_t i(0); i < N; i++)
    U.at( iCell, iFields_parents[i] ) = tmp[i]/ns;
}

template< Target target, bool mask_filter, typename Array, size_t N >
void restriction_from_parents(ForeachCell& foreach_cell, Array& U, 
  const level_t level, 
  IterationSpace_levels& iterationspace_levels, 
  const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children) 
{
  static_assert( (Target::INTERMEDIATES_LOCAL == target) | (Target::INTERMEDIATES_GHOST == target) | (Target::INTERMEDIATES == target) , "Restriction target should be an intermediate" );
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool leaves_ghost = has_leaves_ghost<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool intermediates_ghost = has_intermediates_ghost<target>();
  const int ndim = foreach_cell.getDim();

  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell("average_parent_cell", iter_space_level,
    KOKKOS_LAMBDA( CellIndex& iCell)
  {
    restriction_from_parents_kernel<mask_filter>(U, iCell, lmesh, ndim, iFields_parents, iFields_children);
  }); 
}

/**
* @brief Copy multiple field components between arrays across a range of grid levels.
*
* Copies values from source to destination fields for selected grid cell types
* (leaves, intermediates, ghosts, or combinations thereof). Operates across all levels
* in the specified range.
*
* @tparam target Target cell type(s) to process (LEAVES, INTERMEDIATES, GHOSTS, BOTH, etc.).
* @tparam Array Type of field data array.
* @tparam T Integer type for field indices.
* @tparam N Number of field components to copy.
* @param foreach_cell ForeachCell utility for iterating through octants.
* @param U Main field array.
* @param level_min Minimum grid level to include.
* @param level_max Maximum grid level to include.
* @param iFields_src Field indices to copy from.
* @param iFields_dst Field indices to copy to.
*/
template <Target target, typename Array, typename T, size_t N>
void copy_fields(const ForeachCell& foreach_cell, Array& U, const level_t level, IterationSpace_levels& iterationspace_levels, const Kokkos::Array<T, N>& iFields_src, const Kokkos::Array<T, N>& iFields_dst)
{
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool leaves_ghost = has_leaves_ghost<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool intermediates_ghost = has_intermediates_ghost<target>();

  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell("Copy leaves", iter_space_level,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    for (size_t i(0ul); i < N; i++)
      U.at(iCell, iFields_dst[i]) = U.at(iCell, iFields_src[i]);
  });
};


/**
* @brief Fill specified fields with constant values over selected grid levels.
*
* Sets field values to given constants across leaf, intermediate, and/or ghost cells,
* depending on the `target` template parameter. Operates over the specified level range.
*
* @tparam target Target cell type(s) to fill (LEAVES, INTERMEDIATES, GHOSTS, BOTH, etc.).
* @tparam Array Type of field data array.
* @tparam Integer_t Integer type for field indices.
* @tparam Real_t Numeric type for field values.
* @tparam N Number of fields to fill.
* @param foreach_cell ForeachCell utility for iterating over octants.
* @param U Main field array.
* @param min_level Minimum grid level to include (inclusive).
* @param max_level Maximum grid level to include (inclusive).
* @param iFields Array of field indices specifying which fields to fill.
* @param values Array of values corresponding to each field index.
*/
template <Target target, typename Array, typename Integer_t, typename Real_t, size_t N>
void fill_fields(const ForeachCell& foreach_cell, Array& U, const level_t level, IterationSpace_levels& iterationspace_levels, const Kokkos::Array<Integer_t, N>& iFields, const Kokkos::Array<Real_t, N>& values)
{
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool leaves_ghost = has_leaves_ghost<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool intermediates_ghost = has_intermediates_ghost<target>();

  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell("Fill leaves", iter_space_level,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    for (size_t i(0ul); i < N; i++)
      U.at(iCell, iFields[i]) = values[i];
  });
}

/**
  * @brief Compute interpolated fine-level value from coarse parent cells.
  * 
  * IMPORTANT: This routine does not compute the prolongation for bigger neighbours
  *            It is designed for Multigrid purposes, where bigger neighbours (mask < 0)
  *            do not contribute to the prolongated result.
  *
  * Performs first-order prolongation (trilinear interpolation) using the parent
  * and neighboring coarse cells to compute an interpolated value for a fine-level cell.
  *
  * @tparam Array_t Type of data arrays.
  * @tparam Integer_t Integer type for field index.
  * @param U Main data array.
  * @param Uintermediate Intermediate data array.
  * @param level Current grid level.
  * @param iCell Index of the fine cell to interpolate.
  * @param iter_space Iteration space describing the grid.
  * @param Ifield Field index being interpolated.
  * @return Interpolated value for the fine cell.
  */
template< typename Array_t, size_t N >
KOKKOS_INLINE_FUNCTION
Kokkos::Array<real_t, N> cic_interpolation_kernel(const Array_t& U, const LightOctree& lmesh, const level_t level, const CellIndex& iCell, const Kokkos::Array<int, N>& Ifields_parents, const Kokkos::Array<int, N>& Ifields_children) 
{
  const int8_t shift_x = 2u * (iCell.i % 2u) - 1u;
  const int8_t shift_y = 2u * (iCell.j % 2u) - 1u;
  const int8_t shift_z = 2u * (iCell.k % 2u) - 1u;

  ForeachCell::SearchMode_intermediates search_neighbor_intermediate(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::GETLEAF);

  Kokkos::Array<real_t, N> result;
  for (size_t i = 0; i < N; i++)
    result[i] = 0;

  for( int8_t dk=0; dk<2; dk++ )
  for( int8_t dj=0; dj<2; dj++ )
  for( int8_t di=0; di<2; di++ )
  {
    const real_t f = (0.75 - 0.5*di)*(0.75 - 0.5*dj)*(0.75 - 0.5*dk);
    const int8_t offset_x = di * shift_x;
    const int8_t offset_y = dj * shift_y;
    const int8_t offset_z = dk * shift_z;
    CellIndex iCell_n = iCell.getNeighbor( {offset_x, offset_y, offset_z}, search_neighbor_intermediate );
    const auto Ifield_neighbour = (iCell_n.status == CellIndex::BIGGER) ? Ifields_children : Ifields_parents;

    for (size_t i = 0; i < N; i++)
    {
      real_t cell_value = U.at( iCell_n, Ifield_neighbour[i] );
      result[i] += f * cell_value;
    }
  }
  return result;
}

/**
  * @brief Compute interpolated fine-level value from coarse parent cells.
  * 
  * IMPORTANT: This routine does not compute the prolongation for bigger neighbours
  *            It is designed for Multigrid purposes, where bigger neighbours (mask < 0)
  *            do not contribute to the prolongated result.
  *
  * Performs first-order prolongation (trilinear interpolation) using the parent
  * and neighboring coarse cells to compute an interpolated value for a fine-level cell.
  *
  * @tparam Array_t Type of data arrays.
  * @tparam Integer_t Integer type for field index.
  * @param U Main data array.
  * @param Uintermediate Intermediate data array.
  * @param level Current grid level.
  * @param iCell Index of the fine cell to interpolate.
  * @param iter_space Iteration space describing the grid.
  * @param Ifield Field index being interpolated.
  * @return Interpolated value for the fine cell.
  */
template< bool mask_filter, typename Array_t, size_t N >
KOKKOS_INLINE_FUNCTION
Kokkos::Array<real_t, N> cic_interpolation_correction_kernel(const Array_t& U, const LightOctree& lmesh, const level_t level, const CellIndex& iCell, const Kokkos::Array<int, N>& Ifields_parents) 
{
  const int8_t shift_x = 2u * (iCell.i % 2u) - 1u;
  const int8_t shift_y = 2u * (iCell.j % 2u) - 1u;
  const int8_t shift_z = 2u * (iCell.k % 2u) - 1u;

  constexpr int BIGGER_CELL = CellIndex::INVALID;
  ForeachCell::SearchMode_intermediates search_neighbor_intermediate(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::INVALID);

  Kokkos::Array<real_t, N> result;
  for (size_t i = 0; i < N; i++)
    result[i] = 0;

  for( int8_t dk=0; dk<2; dk++ )
  for( int8_t dj=0; dj<2; dj++ )
  for( int8_t di=0; di<2; di++ )
  {
    const real_t f = (0.75 - 0.5*di)*(0.75 - 0.5*dj)*(0.75 - 0.5*dk);
    const int8_t offset_x = di * shift_x;
    const int8_t offset_y = dj * shift_y;
    const int8_t offset_z = dk * shift_z;
    CellIndex iCell_n = iCell.getNeighbor( {offset_x, offset_y, offset_z}, search_neighbor_intermediate );

    if constexpr (mask_filter)
    {
      DYABLO_ASSERT_KOKKOS_DEBUG(iCell_n.status != BIGGER_CELL, "Prolongation on mask_filtered levels cannot have bigger neighbors because it cannot be a leaf")
      const real_t mask = U.at(iCell_n, Imask);
      if (mask <= 0.) continue;
    }
    else
    {
      if (iCell_n.status == BIGGER_CELL) continue;
    }

    for (size_t i = 0; i < N; i++)
    {
      real_t cell_value = U.at( iCell_n, Ifields_parents[i] );
      result[i] += f * cell_value;
    }
  }
  return result;
}

/**
  * @brief Compute interpolated fine-level value from coarse parent cells.
  *
  * Performs first-order prolongation (trilinear interpolation) using the parent
  * and neighboring coarse cells to compute an interpolated value for a fine-level cell.
  *
  * @tparam Array_t Type of data arrays.
  * @tparam Integer_t Integer type for field index.
  * @param U Main data array.
  * @param Uintermediate Intermediate data array.
  * @param level Current grid level.
  * @param iCell Index of the fine cell to interpolate.
  * @param iter_space Iteration space describing the grid.
  * @param Ifield Field index being interpolated.
  * @return Interpolated value for the fine cell.
  */
template< typename Array_t >
KOKKOS_INLINE_FUNCTION
real_t cic_interface_kernel(const Array_t& U, const level_t level, const CellIndex& iCell, const LightOctree& lmesh, const CellIndex::offset_t& offset) 
{
  real_t result(0.);
  uint32_t counter(0u);
  const int8_t offset_x = (!abs(offset[IX])); 
  const int8_t offset_y = (!abs(offset[IY])); 
  const int8_t offset_z = (!abs(offset[IZ]));
  constexpr Kokkos::Array<real_t, 4> tmp = {9./32., 3./32., 3./32., 1./32.};

  // If intermediate, neighbour is at same level. If leaf, neighbour is same level or bigger.
  ForeachCell::SearchMode_intermediates search_neighbor_intermediate(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::GETLEAF);

  for (int8_t i(0); i <= offset_x; i++)
  for (int8_t j(0); j <= offset_y; j++)
  for (int8_t k(0); k <= offset_z; k++)
  {
    for (int8_t l(0); l <= 1; l++)
    {
      const int8_t shift_x = l*offset[IX] + i * (2u*(iCell.i % 2u) - 1u);
      const int8_t shift_y = l*offset[IY] + j * (2u*(iCell.j % 2u) - 1u);
      const int8_t shift_z = l*offset[IZ] + k * (2u*(iCell.k % 2u) - 1u);
      const CellIndex::offset_t shift = {shift_x, shift_y, shift_z};
      const CellIndex iCell_n = iCell.getNeighbor(shift, search_neighbor_intermediate);
      const auto Ifield_neighbour = (iCell_n.status == CellIndex::BIGGER) ? Isolution : Iresidual;
      result += tmp[counter]*U.at( iCell_n, Ifield_neighbour ); ;
    }
    counter++;
  }
  return result;
}

/**
  * @brief Apply first-order prolongation (interpolation) from coarse to fine levels.
  *
  * Uses parent cell data to interpolate fine-level field values for selected cell types
  * (leaves, intermediates, or both). Operates at the specified level.
  *
  * @tparam target Target cell type(s) for prolongation (LEAVES, INTERMEDIATES, BOTH, etc.).
  * @tparam Array Type of field data array.
  * @tparam Integer_t Integer type for field index.
  * @param foreach_cell ForeachCell utility for iterating through octants.
  * @param U Main field array.
  * @param Uintermediate Intermediate field array.
  * @param octree_by_level Octree structure organized by level.
  * @param level Grid level to apply prolongation at.
  * @param Ifield Field index to interpolate.
  */
template <Target target, typename Array, size_t N>
void injection_from_children(const ForeachCell& foreach_cell, Array& U, const LightOctree& lmesh, const level_t level, IterationSpace_levels& iterationspace_levels, const Kokkos::Array<int, N>& Ifields_parents, const Kokkos::Array<int, N>& Ifields_children) 
{
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool leaves_ghost = has_leaves_ghost<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool intermediates_ghost = has_intermediates_ghost<target>();
  // Straight injection from parent (Zeroth order prolongation)
  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell( "Injection", iter_space_level,
    KOKKOS_LAMBDA( const CellIndex& iCell)
  {
    const CellIndex iCell_p = iCell.getParent(lmesh);
    for (size_t i = 0; i < N; i++)
      U.at(iCell, Ifields_children[i]) = U.at( iCell_p, Ifields_parents[i]);
  });
}

/**
  * @brief Apply first-order prolongation (interpolation) from coarse to fine levels.
  * 
  * IMPORTANT: This routine does not necessarily compute the injection for all parent.
  *            It is designed for Multigrid purposes, where parents can have (mask < 0)
  *            and do not contribute to the prolongated result.
  *
  * Uses parent cell data to interpolate fine-level field values for selected cell types
  * (leaves, intermediates, or both). Operates at the specified level.
  *
  * @tparam target Target cell type(s) for prolongation (LEAVES, INTERMEDIATES, BOTH, etc.).
  * @tparam Array Type of field data array.
  * @tparam Integer_t Integer type for field index.
  * @param foreach_cell ForeachCell utility for iterating through octants.
  * @param U Main field array.
  * @param Uintermediate Intermediate field array.
  * @param octree_by_level Octree structure organized by level.
  * @param level Grid level to apply prolongation at.
  * @param Ifield Field index to interpolate.
  */

template <bool mask_filter, typename Array_t, size_t N>
KOKKOS_INLINE_FUNCTION
void injection_correction_from_children_kernel(Array_t& U, 
  const CellIndex& iCell, const LightOctree& lmesh, 
  const Kokkos::Array<int, N>& Ifields_parents, const Kokkos::Array<int, N>& Ifields_children)
{
  if constexpr(mask_filter)
  {
    const real_t mask = U.at(iCell, Imask);
    if (mask <= 0.) return;
  }

  const CellIndex iCell_p = iCell.getParent(lmesh);
  for (size_t i = 0; i < N; i++)
    U.at(iCell, Ifields_children[i]) = U.at( iCell_p, Ifields_parents[i]);

  if constexpr(mask_filter)
  {
    const real_t mask_p = U.at(iCell_p, Imask);
    if (mask_p <= 0.)
    {
      for (size_t i = 0; i < N; i++)
        U.at(iCell, Ifields_children[i]) = 0.;
    }
  }
}

template <Target target, bool mask_filter, typename Array, size_t N>
void injection_correction_from_children(const ForeachCell& foreach_cell, Array& U, const LightOctree& lmesh, const level_t level, IterationSpace_levels& iterationspace_levels, const Kokkos::Array<int, N>& Ifields_parents, const Kokkos::Array<int, N>& Ifields_children) 
{
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool leaves_ghost = has_leaves_ghost<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool intermediates_ghost = has_intermediates_ghost<target>();
  // Straight injection from parent (Zeroth order prolongation)
  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell( "Injection", iter_space_level,
    KOKKOS_LAMBDA( const CellIndex& iCell)
  {
    injection_correction_from_children_kernel<mask_filter>(U, iCell, lmesh, Ifields_parents, Ifields_children);
  });
}

/**
  * @brief Apply Linear prolongation (interpolation) from coarse to fine levels.
  *
  */
template <Target target, typename Array, size_t N>
void prolongation(const ForeachCell& foreach_cell, Array& U, const LightOctree& lmesh, const level_t level, IterationSpace_levels& iterationspace_levels, const Kokkos::Array<int, N>& Ifields_parents, const Kokkos::Array<int, N>& Ifields_children) 
{
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool leaves_ghost = has_leaves_ghost<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool intermediates_ghost = has_intermediates_ghost<target>();

  // First-order prolongation
  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell( "Interpolation", iter_space_level,
    KOKKOS_LAMBDA( const CellIndex& iCell )
  {
    const auto result = cic_interpolation_kernel(U, lmesh, level, iCell, Ifields_parents, Ifields_children);
    for (size_t i = 0; i < N; i++)
      U.at(iCell, Ifields_children[i]) += result[i];
  });
}

/**
  * @brief Apply Linear prolongation (interpolation) from coarse to fine levels.
  *
  * IMPORTANT: This routine does not compute the prolongation for bigger neighbours.
  *            It is designed for Multigrid purposes, where bigger neighbours (mask < 0)
  *            do not contribute to the prolongated result.
  */

template <bool mask_filter, typename Array_t, size_t N>
KOKKOS_INLINE_FUNCTION
void prolongation_correction_kernel(Array_t& U, const LightOctree& lmesh, const level_t level, const CellIndex& iCell, const Kokkos::Array<int, N>& Ifields_parents, const Kokkos::Array<int, N>& Ifields_children)
{
  if constexpr(mask_filter)
  {
    const real_t mask = U.at(iCell, Imask);
    if (mask <= 0.) return;
  }

  const auto result = cic_interpolation_correction_kernel<mask_filter>(U, lmesh, level, iCell, Ifields_parents);
  for (size_t i = 0; i < N; i++)
    U.at(iCell, Ifields_children[i]) += result[i];
}


template <Target target, bool mask_filter, typename Array, size_t N>
void prolongation_correction(const ForeachCell& foreach_cell, Array& U, const LightOctree& lmesh, const level_t level, IterationSpace_levels& iterationspace_levels, const Kokkos::Array<int, N>& Ifields_parents, const Kokkos::Array<int, N>& Ifields_children) 
{
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool leaves_ghost = has_leaves_ghost<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool intermediates_ghost = has_intermediates_ghost<target>();

  // First-order prolongation
  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell( "Interpolation", iter_space_level,
    KOKKOS_LAMBDA( const CellIndex& iCell )
  {
    prolongation_correction_kernel<mask_filter>(U, lmesh, level, iCell, Ifields_parents, Ifields_children);
  });
}

/**
* @brief Exchange ghost cell data between neighboring MPI ranks at a given level.
*
* Synchronizes field values for ghost cells using the specified ghost communicator.
* Ensures boundary consistency between subdomains after updates or smoothing steps.
*
* @param[in] level Grid level to perform the exchange on.
* @param[in] ghost_comm Ghost communicator handling MPI data exchange.
*/
template <Target target >
void exchange_ghosts_at_level(UserData& U_, const level_t level, const std::vector< std::string >& exchange_vars, const GhostCommPair& ghost_comm, Subset_levels& subset_levels, const MpiComm& mpi_comm)
{
  const bool is_single_MPI_process = (mpi_comm.MPI_Comm_size() == 1);
  if (is_single_MPI_process) return;
  
  std::vector<UserData::FieldAccessor::FieldInfo> field_info;
  for(uint8_t i(0); i < exchange_vars.size(); i++)
    field_info.push_back( {exchange_vars[i],i} );

  auto Uexchange = U_.getAccessor_fulltree(field_info);
  if constexpr (target == Target::LEAVES_LOCAL || target == Target::LOCALS) 
  {
    const auto ghostcomm = ghost_comm.leaves;
    const auto subset_level = subset_levels.getGhostCommunicatorSubset_level(level, ghostcomm);
    ghostcomm.exchange_ghosts_subset( Uexchange, subset_level );
  }
  if constexpr (target == Target::INTERMEDIATES_LOCAL || target == Target::LOCALS) 
  {
    const auto ghostcomm = ghost_comm.intermediates;
    const auto subset_level = subset_levels.getGhostCommunicatorSubset_level(level, ghostcomm);
    ghostcomm.exchange_ghosts_subset( Uexchange, subset_level );
  }
};

/**
* @brief Reduce ghost cell data across neighboring MPI ranks.
*
* Accumulates or averages ghost cell values shared between domains to ensure
* consistency after multigrid operations or restriction steps.
*
* @param[in] level Grid level to perform the reduction on.
* @param[in] ghost_comm Ghost communicator handling MPI data reduction.
*/
template <Target target >
void reduce_ghosts_at_level(UserData& U_, const level_t level, const std::vector< std::string >& exchange_vars, const GhostCommPair& ghost_comm, Subset_levels& subset_levels, const MpiComm& mpi_comm)
{
  const bool is_single_MPI_process = (mpi_comm.MPI_Comm_size() == 1);
  if (is_single_MPI_process) return;

  std::vector<UserData::FieldAccessor::FieldInfo> field_info;
  for(uint8_t i(0); i < exchange_vars.size(); i++)
    field_info.push_back( {exchange_vars[i], i} );

  auto Uexchange = U_.getAccessor_fulltree(field_info);
  if constexpr (target == Target::LEAVES_LOCAL || target == Target::LOCALS) 
  {
    const auto ghostcomm = ghost_comm.leaves;
    const auto subset_level = subset_levels.getGhostCommunicatorSubset_level(level, ghostcomm);
    ghostcomm.reduce_ghosts_subset( Uexchange, subset_level );

  }
  if constexpr (target == Target::INTERMEDIATES_LOCAL || target == Target::LOCALS) 
  {
    const auto ghostcomm = ghost_comm.intermediates;
    const auto subset_level = subset_levels.getGhostCommunicatorSubset_level(level, ghostcomm);
    ghostcomm.reduce_ghosts_subset( Uexchange, subset_level );
  }
};

/**
* @brief Initialize ghost cell communicators for all grid levels.
*
* Constructs communication structures used for halo exchanges and reductions
* between neighboring MPI ranks. Called once during solver setup.
*/
inline GhostCommPair make_ghost_comms(AMRmesh& amr_mesh, const Shape_t& iter_space, const int ghost_count)
{
  GhostCommunicator ghost_comm_leaves(amr_mesh, iter_space, ghost_count, false);
  GhostCommunicator ghost_comm_intermediates(amr_mesh, iter_space, ghost_count, true);
  return {ghost_comm_leaves, ghost_comm_intermediates};
}

} // namespace multigrid_utils

/**
 * @brief Solves a generic function using the linear Multigrid algorithm
 * 
 * @param[in,out] U_ UserData structure to update
 * @param[in] ghost_comms Minimal Ghost communicator used for MPI ghost data exchanges.
*/
template<class Theory_impl>
void Multigrid<Theory_impl>::solve(UserData& U_, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels) 
{
  DYABLO_ASSERT_KOKKOS_DEBUG( check_parents(), "Parent check failed" );
  DYABLO_ASSERT_KOKKOS_DEBUG( check_neighbors(), "Neighbors check failed" );
  ForeachCell& foreach_cell = pdata->foreach_cell;
  auto& amr_mesh = foreach_cell.get_amr_mesh();
  const LightOctree& lmesh = amr_mesh.getLightOctree();
  const MpiComm& mpi_comm = amr_mesh.getMpiComm();
  const int mpi_rank = mpi_comm.MPI_Comm_rank();
  const level_t level_coarse = amr_mesh.get_level_min();
  const level_t level_max = amr_mesh.get_level_max();
  const real_t epsilon = pdata->MG_eps;
  if (mpi_rank == 0) printf("Coarse Multigrid\n");
  real_t residual_value = std::numeric_limits<real_t>::max();
  residual<KernelMode::UNIFORM>(level_coarse, iterationspace_levels);
  residual_value = L2_norm<Iresidual>(level_coarse, iterationspace_levels);
  if (mpi_rank == 0) printf("Level %d Initial residual %.8e\n", level_coarse, residual_value);
  // Create uniform grid
  UniformGrid uniform_grid(level_coarse, pdata->U.getShape(), pdata->boundarycondition, pdata->xmin, pdata->xmax, pdata->ymin, pdata->ymax, pdata->zmin, pdata->zmax);
  constexpr bool without_mask_filter = false; 
  
  // Truncation error
  operator_stencil<KernelMode::UNIFORM>(level_coarse, iterationspace_levels); // Operator stored in residual
  restrict_to_uniform_grid<without_mask_filter>(uniform_grid, iterationspace_levels, kokkos_array<int>(Sol, Rhs), kokkos_array<int>(Isolution, Iresidual));
  uniform_grid.operator_stencil<KernelMode::UNIFORM>(uniform_grid.get_level_max());
  real_t truncation = uniform_grid.truncation_norm(uniform_grid.get_level_max());
  const real_t threshold = epsilon * truncation;
  do
  {   
    //mg_cycle<MgGrid::COARSE, Cycle::V>(U_, uniform_grid, level_coarse, 0, iterationspace_levels, ghost_comms, subset_levels);
    V_cycle_uniform<KernelMode::UNIFORM>(U_, uniform_grid, iterationspace_levels, ghost_comms, subset_levels);
    residual<KernelMode::UNIFORM>(level_coarse, iterationspace_levels);
    residual_value = L2_norm<Iresidual>(level_coarse, iterationspace_levels);
    if (mpi_rank == 0) printf("Level %d, | Residual = %.8e | Threshold = %.8e |\n", level_coarse, residual_value, threshold);
  } while (residual_value > threshold);
  multigrid_utils::copy_fields<Target::ALL>(foreach_cell, pdata->Ufulltree, level_coarse, iterationspace_levels, kokkos_array<int>(Isolution), kokkos_array<int>(Ifield));
  
  if (mpi_rank == 0) printf("AMR Multigrid\n");
  for (level_t ilevel = level_coarse+1; ilevel <= level_max; ilevel++) 
  {
    const level_t coarsest_amr_level = std::max(0, ilevel - pdata->mg_amr_level_range - 1); // TODO: Maybe check if negative octant level can still make sense for cells
    compute_mask(U_, uniform_grid, coarsest_amr_level, ilevel, iterationspace_levels, ghost_comms, subset_levels); // TODO: compute_mask should also filter the iOcts?

    multigrid_utils::injection_from_children<Target::LOCALS>(foreach_cell, pdata->Ufulltree, lmesh, ilevel, iterationspace_levels, kokkos_array<int>(Isolution), kokkos_array<int>(Iresidual));
    multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(U_, ilevel, {"res"}, ghost_comms, subset_levels, mpi_comm);
    compute_coarse_fine_transition(ilevel, iterationspace_levels); // TODO: Fuse some redundant calculations with the prolongation?
    multigrid_utils::prolongation<Target::LOCALS>(foreach_cell, pdata->Ufulltree, lmesh, ilevel, iterationspace_levels, kokkos_array<int>(Iresidual), kokkos_array<int>(Isolution));
    multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(U_, ilevel, {"solution"}, ghost_comms, subset_levels, mpi_comm);
    // Truncation
    operator_stencil<KernelMode::AMR>(ilevel, iterationspace_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(U_, ilevel, {"res"}, ghost_comms, subset_levels, mpi_comm);
    multigrid_utils::restriction_from_parents<Target::INTERMEDIATES_LOCAL, without_mask_filter>(foreach_cell, pdata->Ufulltree, ilevel - 1, iterationspace_levels, kokkos_array<int>(Isolution, Irhs), kokkos_array<int>(Isolution, Iresidual));
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(U_, ilevel - 1, {"solution"}, ghost_comms, subset_levels, mpi_comm);
    operator_stencil<KernelMode::MASKED_UNIFORM>(ilevel - 1, iterationspace_levels);
    const real_t truncation = truncation_norm(ilevel - 1, iterationspace_levels);
    const real_t threshold = epsilon * truncation;
    
    do
    { 
      //mg_cycle<MgGrid::AMR, Cycle::V>(U_, uniform_grid, ilevel, coarsest_amr_level, iterationspace_levels, ghost_comms, subset_levels);
      V_cycle_amr(U_, uniform_grid, ilevel, coarsest_amr_level, iterationspace_levels, ghost_comms, subset_levels);
      residual<KernelMode::AMR>(ilevel, iterationspace_levels);
      residual_value = L2_norm<Iresidual>(ilevel, iterationspace_levels);
      if (mpi_rank == 0) printf("Level %d, | Residual = %.8e | Threshold = %.8e |\n", ilevel, residual_value, threshold);
    } while (residual_value > threshold);

    multigrid_utils::copy_fields<Target::ALL>(foreach_cell, pdata->Ufulltree, ilevel, iterationspace_levels, kokkos_array<int>(Isolution), kokkos_array<int>(Ifield));
  }
}
/**
 * @brief Perform a multigrid V-cycle to solve a solution on a uniform grid at a given level.
 * 
 * This function applies pre- and post-smoothing steps, computes residuals,
 * performs restriction and prolongation operations between levels, and handles MPI ghost
 * data exchanges for distributed memory parallelism. It calls vcycle_correction_coarse for recursive correction.
 * 
 * @param[in] U_ Reference to the user data containing solution and residual arrays.
 * @param[in] level The current multigrid level on which to perform the V-cycle.
 * @param[in] ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
template<MgGrid grid, Cycle cycle>
void Multigrid<Theory_impl>::mg_cycle(UserData& U_, UniformGrid& uniform_grid, const level_t level, const level_t coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels)
{
    constexpr KernelMode kernel = KernelSelector<grid>::fine;
    constexpr Target target = TargetSelector::fine;
    mg_cycle_kernel<grid, cycle, kernel, target>(U_, uniform_grid, level, coarsest_level, iterationspace_levels, ghost_comms, subset_levels);
}
template<class Theory_impl>
template<MgGrid grid, Cycle cycle, KernelMode kernel_mode, Target target>
void Multigrid<Theory_impl>::mg_cycle_kernel(UserData& U_, UniformGrid& uniform_grid, const level_t level, const level_t coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels)
{
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  /** std::make_index_sequence<N> generates the type
   *   std::index_sequence<0, 1, ..., N-1>
   * which is then used to *unroll* the recursion at compile time.
  **/
  mg_cycle_impl<grid, cycle, kernel_mode, target>(U_, uniform_grid, level, coarsest_level, iterationspace_levels, ghost_comms, subset_levels, std::make_index_sequence<std::tuple_size_v<decltype(CyclePolicy<cycle>::next)>>{});
  // Post-smoothing
  smoothing<kernel_mode>(U_, pdata->Npost, level, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<target>(U_, level, {"solution"}, ghost_comms, subset_levels, mpi_comm);
}
template<class Theory_impl>
template<MgGrid grid, Cycle cycle, KernelMode kernel_mode, Target target, std::size_t... Is>
void Multigrid<Theory_impl>::mg_cycle_impl(UserData& U_, UniformGrid& uniform_grid, const level_t level, const level_t coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels, std::index_sequence<Is...>)
{
  /* This fold expression expands into one mg_descent call per index Is.
   * For example: V-cycle  -> Is = {0}, F-cycle  -> Is = {0, 1}, W-cycle  -> Is = {0, 1} */
  ( 
    mg_cycle_pass<Is, grid, cycle, kernel_mode, target>(U_, uniform_grid, level, coarsest_level, iterationspace_levels, ghost_comms, subset_levels), 
    ... 
  );
}
template<class Theory_impl>

template<std::size_t I, MgGrid grid, Cycle cycle, KernelMode kernel_mode, Target target>
void Multigrid<Theory_impl>::mg_cycle_pass(UserData& U_, UniformGrid& uniform_grid, const level_t level, const level_t coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels)
{
  mg_descent<grid, kernel_mode, target>(U_, uniform_grid, level, coarsest_level, iterationspace_levels , ghost_comms, subset_levels,
    [this]<KernelMode km>(auto& U, auto ugrid, auto l, auto c, auto& i, auto& g, auto& s) 
  {
    // Coarser levels always solve correction equations on intermediates
    this->mg_cycle_kernel<grid, CyclePolicy<cycle>::next[I], km, Target::INTERMEDIATES_LOCAL>(U, ugrid, l, c, i, g, s);
  });
}
template<class Theory_impl>
template<MgGrid grid, KernelMode kernel_mode, Target target, typename RecurseFn>
void Multigrid<Theory_impl>::mg_descent(UserData& U_, UniformGrid& uniform_grid, const level_t level, const level_t coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels, RecurseFn&& recurse)
{
  constexpr KernelMode coarser_kernel = KernelSelector<grid>::coarser;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const level_t level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  constexpr bool mask_filter = (kernel_mode == KernelMode::MASKED_UNIFORM);

  if (level == coarsest_level)
  {
    smoothing<coarser_kernel>(U_, pdata->Npre, level, iterationspace_levels, ghost_comms, subset_levels);
  }
  else
  {
    smoothing<kernel_mode>(U_, pdata->Npre, level, iterationspace_levels, ghost_comms, subset_levels);
    multigrid_utils::exchange_ghosts_at_level<target>(U_, level, {"solution"}, ghost_comms, subset_levels, mpi_comm);
    residual<kernel_mode>(level, iterationspace_levels);

    if (level == level_coarse)
    {
      // No need to exchange residuals since we restrict from local children
      restrict_to_uniform_grid<mask_filter>(uniform_grid, iterationspace_levels, kokkos_array<int>(Rhs), kokkos_array<int>(Iresidual));
      const level_t level_diff = level_coarse - coarsest_level;
      uniform_grid.V_cycle<coarser_kernel>(pdata->Npre, pdata->Npost, level_diff);
      prolongation_from_uniform_grid<target, mask_filter>(uniform_grid, iterationspace_levels);
    }
    else
    {
      multigrid_utils::exchange_ghosts_at_level<target>(U_, level, {"res"}, ghost_comms, subset_levels, mpi_comm);
      multigrid_utils::restriction_from_parents<Target::INTERMEDIATES_LOCAL, mask_filter>(foreach_cell, pdata->Ufulltree, level - 1, iterationspace_levels, kokkos_array<int>(Irhs), kokkos_array<int>(Iresidual));
      m_theory.template initialise_lhs_from_rhs<Target::INTERMEDIATES_LOCAL>(level - 1, iterationspace_levels);
      multigrid_utils::exchange_ghosts_at_level<target>(U_, level - 1, {"solution"}, ghost_comms, subset_levels, mpi_comm);
      recurse.template operator()<coarser_kernel>(U_, uniform_grid, level - 1, coarsest_level, iterationspace_levels, ghost_comms, subset_levels);
      multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(U_, level - 1, {"solution"}, ghost_comms, subset_levels, mpi_comm);
      Prolongation_correction<target, mask_filter>(U_, level, iterationspace_levels, ghost_comms, subset_levels);
    }
    multigrid_utils::exchange_ghosts_at_level<target>(U_, level, {"solution"}, ghost_comms, subset_levels, mpi_comm);
  }
}

template<class Theory_impl> 
template<KernelMode kernel_mode>
void Multigrid<Theory_impl>::V_cycle_uniform(UserData& U_, UniformGrid& uniform_grid, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels, const int level_diff)
{
  static_assert((kernel_mode == KernelMode::UNIFORM) | (kernel_mode == KernelMode::MASKED_UNIFORM), "KernelMode in V_cycle_uniform should be 'UNIFORM' or 'MASKED_UNIFORM'");

  ForeachCell& foreach_cell = pdata->foreach_cell;
  const level_t level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  constexpr bool mask_filter = (kernel_mode == KernelMode::MASKED_UNIFORM);
  constexpr Target target = (KernelMode::UNIFORM == kernel_mode) ? Target::LOCALS : Target::INTERMEDIATES_LOCAL;

  smoothing<kernel_mode>(U_, pdata->Npre, level_coarse, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<target>(U_, level_coarse, {"solution"}, ghost_comms, subset_levels, mpi_comm);
  residual<kernel_mode>(level_coarse, iterationspace_levels);
  
  restrict_to_uniform_grid<mask_filter>(uniform_grid, iterationspace_levels, kokkos_array<int>(Rhs), kokkos_array<int>(Iresidual));
  uniform_grid.V_cycle<kernel_mode>(pdata->Npre, pdata->Npost, level_diff);
  prolongation_from_uniform_grid<target, mask_filter>(uniform_grid, iterationspace_levels);

  multigrid_utils::exchange_ghosts_at_level<target>(U_, level_coarse, {"solution"}, ghost_comms, subset_levels, mpi_comm);
  smoothing<kernel_mode>(U_, pdata->Npost, level_coarse, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<target>(U_, level_coarse, {"solution"}, ghost_comms, subset_levels, mpi_comm);
}

template<class Theory_impl> 
void Multigrid<Theory_impl>::V_cycle_amr(UserData& U_, UniformGrid& uniform_grid, const level_t level_max, const level_t coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels)
{
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const level_t level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  const level_t level_min = (level_coarse > coarsest_level) ? level_coarse : coarsest_level;
  constexpr bool with_mask_filter = true;
  constexpr bool without_mask_filter = false;

  // Fine Pre-smoothing + restriction of residual
  smoothing<KernelMode::AMR>(U_, pdata->Npre, level_max, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(U_, level_max, {"solution"}, ghost_comms, subset_levels, mpi_comm);
  residual<KernelMode::AMR>(level_max, iterationspace_levels);
  multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(U_, level_max, {"res"}, ghost_comms, subset_levels, mpi_comm);
  multigrid_utils::restriction_from_parents<Target::INTERMEDIATES_LOCAL, with_mask_filter>(foreach_cell, pdata->Ufulltree, level_max - 1, iterationspace_levels, kokkos_array<int>(Irhs), kokkos_array<int>(Iresidual));
  m_theory.template initialise_lhs_from_rhs<Target::INTERMEDIATES_LOCAL>(level_max - 1, iterationspace_levels);
  multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(U_, level_max - 1, {"solution"}, ghost_comms, subset_levels, mpi_comm);

  // Fine to coarse sweep
  for (level_t level = level_max - 1; level > level_min; level--)
  {
    smoothing<KernelMode::MASKED_UNIFORM>(U_, pdata->Npre, level, iterationspace_levels, ghost_comms, subset_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(U_, level, {"solution"}, ghost_comms, subset_levels, mpi_comm);
    residual<KernelMode::MASKED_UNIFORM>(level, iterationspace_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(U_, level, {"res"}, ghost_comms, subset_levels, mpi_comm);
    multigrid_utils::restriction_from_parents<Target::INTERMEDIATES_LOCAL, with_mask_filter>(foreach_cell, pdata->Ufulltree, level - 1, iterationspace_levels, kokkos_array<int>(Irhs), kokkos_array<int>(Iresidual));
    m_theory.template initialise_lhs_from_rhs<Target::INTERMEDIATES_LOCAL>(level - 1, iterationspace_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(U_, level - 1, {"solution"}, ghost_comms, subset_levels, mpi_comm);
  }

  // Coarse solve
  if (level_coarse > coarsest_level)
  {
    const level_t level_diff = level_coarse - coarsest_level;
    V_cycle_uniform<KernelMode::MASKED_UNIFORM>(U_, uniform_grid, iterationspace_levels, ghost_comms, subset_levels, level_diff);
  }
  else
  {
    smoothing<KernelMode::MASKED_UNIFORM>(U_, pdata->Npre, coarsest_level, iterationspace_levels, ghost_comms, subset_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(U_, coarsest_level, {"solution"}, ghost_comms, subset_levels, mpi_comm);
  }

  // Coarse to fine sweep
  for (level_t level = level_min + 1; level < level_max; level++)
  {
    Prolongation_correction<Target::INTERMEDIATES_LOCAL, with_mask_filter>(U_, level, iterationspace_levels, ghost_comms, subset_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(U_, level, {"solution"}, ghost_comms, subset_levels, mpi_comm);
    smoothing<KernelMode::MASKED_UNIFORM>(U_, pdata->Npost, level, iterationspace_levels, ghost_comms, subset_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(U_, level, {"solution"}, ghost_comms, subset_levels, mpi_comm);
  }

  // Fine correction + Post smoothing
  Prolongation_correction<Target::LOCALS, without_mask_filter>(U_, level_max, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(U_, level_max, {"solution"}, ghost_comms, subset_levels, mpi_comm);
  smoothing<KernelMode::AMR>(U_, pdata->Npost, level_max, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(U_, level_max, {"solution"}, ghost_comms, subset_levels, mpi_comm);
}


template<class Theory_impl> 
template<Target target, bool mask_filter> 
void Multigrid<Theory_impl>::Prolongation_correction(UserData& U_, const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels)
{
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  
  multigrid_utils::injection_correction_from_children<target, mask_filter>(foreach_cell, pdata->Ufulltree, lmesh, level, iterationspace_levels, kokkos_array<int>(Isolution), kokkos_array<int>(Iresidual));
  multigrid_utils::exchange_ghosts_at_level<target>(U_, level, {"res"}, ghost_comms, subset_levels, mpi_comm);
  multigrid_utils::prolongation_correction<target, mask_filter>(foreach_cell, pdata->Ufulltree, lmesh, level, iterationspace_levels, kokkos_array<int>(Iresidual), kokkos_array<int>(Isolution));
}

template< bool mask_filter, typename Array_t, size_t N >
KOKKOS_INLINE_FUNCTION
void restrict_to_uniform_grid_kernel(
  const Kokkos::View<real_t****> grid, Kokkos::View<real_t****> grid_tmp, const Array_t& U, 
  const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size,
  const ForeachCell::CellMetaData& cells,
  const Kokkos::Array<int, N>& iFields_children)
{
  constexpr real_t inv_ns = 1./8.;
  if constexpr (mask_filter) 
  {
    const real_t mask = U.at(iCell, Imask);
    if (mask <= 0.) return;
  }
  const auto c = cells.getCellCenter( iCell );
  const size_t i = static_cast<size_t>(Kokkos::floor(c[IX] / size[IX])) >> 1;
  const size_t j = static_cast<size_t>(Kokkos::floor(c[IY] / size[IY])) >> 1;
  const size_t k = static_cast<size_t>(Kokkos::floor(c[IZ] / size[IZ])) >> 1;
  if constexpr (mask_filter)
  {
    const real_t mask_p = grid(i, j, k, Mask);
    if (mask_p <= 0) return;
  }
  for (size_t n(0); n < N; n++)
    Kokkos::atomic_add(&grid_tmp(i, j, k, n), U.at(iCell, iFields_children[n]) * inv_ns); 
}


template<class Theory_impl> 
template< bool mask_filter, size_t N >
void Multigrid<Theory_impl>::restrict_to_uniform_grid(
  UniformGrid& uniform_grids, 
  IterationSpace_levels& iterationspace_levels,
  const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children) 
{ // TODO: Add Target?
  const auto& U = pdata->Ufulltree;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  const level_t level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  const level_t level_grid_max = uniform_grids.get_level_max();
  const real_t nCells_1d_coarse = 1 << (level_grid_max+1);
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nCells_1d_coarse), 
        (pdata->ymax-pdata->ymin)/(nCells_1d_coarse), 
        (pdata->zmax-pdata->zmin)/(nCells_1d_coarse)
  };
  auto grid = uniform_grids.at_level(level_grid_max);
  const size_t ncells_1d = grid.extent(0);
  Kokkos::View<real_t****> grid_tmp("Temporary grid", ncells_1d, ncells_1d, ncells_1d, N);

  constexpr bool with_leaves_local = true;
  constexpr bool without_leaves_ghost = false;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_intermediates_ghost = false;

  // TODO: Iterate over parents? If so, take care of not counting ghosts
  const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level_coarse, U.getShape());
  foreach_cell.foreach_cell( "Restriction", iter_space_level, 
    KOKKOS_CLASS_LAMBDA( const CellIndex& iCell )
  {
    restrict_to_uniform_grid_kernel<mask_filter>(grid, grid_tmp, U, iCell, size, cells, iFields_children); 
  });

  // First_mpi_level reduction, common to all tasks
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  const bool has_MPI = mpi_comm.MPI_Comm_size() > 1;

  if (has_MPI)
  {
    #ifdef MPI_IS_CUDA_AWARE 
      Kokkos::fence();
      mpi_comm.MPI_Allreduce(grid_tmp.data(), grid_tmp.data(), grid_tmp.size(), MpiComm::MPI_Op_t::SUM);
      Kokkos::fence();
    #else
      auto hostArray = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), grid_tmp);
      mpi_comm.MPI_Allreduce(hostArray.data(), hostArray.data(), grid_tmp.size(), MpiComm::MPI_Op_t::SUM);
      Kokkos::deep_copy(grid_tmp, hostArray);
    #endif
  }

  Kokkos::parallel_for("Copy back to grid", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {ncells_1d, ncells_1d, ncells_1d}),
    KOKKOS_LAMBDA (const size_t i, const size_t j, const size_t k)
  {
    for (size_t n(0); n < N; n++)
      grid(i, j, k, iFields_parents[n]) = grid_tmp(i, j, k, n);
  });
}

template<bool mask_filter, typename Array_t>
KOKKOS_INLINE_FUNCTION
void prolongation_from_uniform_grid_kernel(const UniformGrid& uniform_grids, const Kokkos::View<real_t****> grid, 
  Array_t& U, const CellIndex& iCell, const real_t ncells_1d,
  const Kokkos::Array<real_t, 3>& size, const ForeachCell::CellMetaData& cells,
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition)
{
  if constexpr (mask_filter)
  {
    const real_t mask = U.at(iCell, Imask);
    if (mask <= 0) return;
  }
  const auto c = cells.getCellCenter( iCell );
  const UniformIndices_t cell_lc = { 
    static_cast<size_t>(Kokkos::floor(c[IX] / size[IX])), 
    static_cast<size_t>(Kokkos::floor(c[IY] / size[IY])), 
    static_cast<size_t>(Kokkos::floor(c[IZ] / size[IZ])) 
  };
  const auto result = uniform_grids.prolongation_kernel<mask_filter>(grid, cell_lc, ncells_1d, boundarycondition);
  U.at( iCell, Isolution ) += result;;
}

template<class Theory_impl>
template<Target target, bool mask_filter>
void Multigrid<Theory_impl>::prolongation_from_uniform_grid(
  UniformGrid& uniform_grids,
  IterationSpace_levels& iterationspace_levels)
{
  const auto& U = pdata->Ufulltree;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const ForeachCell::CellMetaData& cells = pdata->foreach_cell.getCellMetaData();
  const level_t level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  const level_t level_grid_max = uniform_grids.get_level_max();
  const auto grid = uniform_grids.at_level(level_grid_max);
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool leaves_ghost = has_leaves_ghost<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool intermediates_ghost = has_intermediates_ghost<target>();
  const size_t ncells_1d = 1 << level_grid_max;
  const uint32_t nocts1d = 1 << level_coarse;
  const auto iter_space = pdata->U.getShape();
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3> boundarycondition = pdata->boundarycondition;

  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level_coarse, U.getShape());
  foreach_cell.foreach_cell( "Prolong to coarse cells", iter_space_level,
    KOKKOS_LAMBDA( const CellIndex& iCell)
  {
    prolongation_from_uniform_grid_kernel<mask_filter>(uniform_grids, grid, U, iCell, ncells_1d, size, cells, boundarycondition);
  });
}
/**
 * @brief Computes the L2 norm of the residual at a given grid level.
 * 
 * This function calculates the square root of the sum of squared residuals 
 * from both the leaf cells and the intermediate (coarse) cells at a specified multigrid level.
 * It performs parallel reduction over all relevant cells and uses an MPI reduction 
 * to combine values across all processes.
 * 
 * @param[in] level The multigrid level at which the residual norm is computed.
 * 
 * @return The L2 norm of the residual (i.e., sqrt(sum of squares)) at the given level.
 */
template<class Theory_impl>
template<VarIndex var_index>
real_t Multigrid<Theory_impl>::L2_norm(const level_t level, IterationSpace_levels& iterationspace_levels)
{
  const auto& U = pdata->Ufulltree;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  real_t tmp_sqr(0.);

  constexpr bool with_leaves_local = true;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_leaves_ghost = false;
  constexpr bool without_intermediates_ghost = false;

  const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, U.getShape());
  foreach_cell.reduce_cell("Compute residual norm", iter_space_level,
    KOKKOS_LAMBDA(const CellIndex & iCell, real_t & update_tmp_sqr)
  {
    const real_t tmp = U.at(iCell, var_index);
    update_tmp_sqr += tmp * tmp;
  }, Kokkos::Sum<real_t>(tmp_sqr));

  mpi_comm.MPI_Allreduce( &tmp_sqr, &tmp_sqr, 1, MpiComm::MPI_Op_t::SUM );
  return Kokkos::sqrt(tmp_sqr);
}
/**
 * @brief Computes the L2 norm of the truncation at a given grid level.
 * 
 * This function calculates the square root of the sum of squared truncation (residual slot) 
 * from both the intermediate (coarser) cells at a specified multigrid level.
 * It performs parallel reduction over all relevant cells and uses an MPI reduction 
 * to combine values across all processes.
 * 

 * @param[in] level The multigrid level at which the truncation norm is computed.
 * 
 * @return The L2 norm of the truncation (i.e., sqrt(sum of squares)) at the given level.
 */
template<class Theory_impl>
real_t Multigrid<Theory_impl>::truncation_norm(const level_t level, IterationSpace_levels& iterationspace_levels)
{
  const auto U = pdata->Ufulltree;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  real_t truncation_sqr(0.);
  constexpr bool with_intermediates_local = true;
  constexpr bool without_leaves_local = false;
  constexpr bool without_leaves_ghost = false;
  constexpr bool without_intermediates_ghost = false;

  const auto iter_space_level = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, U.getShape());
  foreach_cell.reduce_cell("Compute truncation norm", iter_space_level,
    KOKKOS_LAMBDA(const CellIndex & iCell, real_t & update_truncation_sqr)
  {
    const real_t truncation_tmp = U.at(iCell, Irhs) - U.at(iCell, Iresidual);
    update_truncation_sqr += truncation_tmp * truncation_tmp;
  }, Kokkos::Sum<real_t>(truncation_sqr));
  mpi_comm.MPI_Allreduce( &truncation_sqr, &truncation_sqr, 1, MpiComm::MPI_Op_t::SUM );
  return Kokkos::sqrt(truncation_sqr);
}
/**
 * @brief Verify access to parent cells for all cells at levels > 0.
 * 
 * This method iterates over all regular and intermediate cells in the data 
 * structure and, for cells with level greater than zero, attempts to 
 * retrieve their parent cell index. The purpose is primarily to check that 
 * parent indexing works correctly without errors. No actual data modification 
 * occurs.
 * 
 * @return Always returns true, indicating completion of the check.
 */
template<class Theory_impl>
bool Multigrid<Theory_impl>::check_parents()
{
  ForeachCell& foreach_cell = pdata->foreach_cell;
  auto& amr_mesh = foreach_cell.get_amr_mesh();
  const LightOctree& lmesh = amr_mesh.getLightOctree();
  const level_t level_coarse = amr_mesh.get_level_min();
  constexpr bool with_leaves_local = true;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_leaves_ghost = false;
  constexpr bool without_intermediates_ghost = false;

  ForeachCell::IterationSpace_fullArray_impl<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost> iter_space_with_intermediates(pdata->Ufulltree.getShape());
  foreach_cell.foreach_cell("Set solution to zero", iter_space_with_intermediates,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    const auto level = lmesh.getLevel(iCell.iOct);
    if (level == level_coarse) return; // Coarsest level has no parent
    const auto lc = lmesh.get_logical_coords(iCell.iOct);
    const auto iCell_p = iCell.getParent(lmesh);
    const auto lcp = lmesh.get_logical_coords(iCell_p.iOct);
    [[maybe_unused]] const bool cond = ( (lc[IX] >> 1u) == lcp[IX] && (lc[IY] >> 1u) == lcp[IY] && (lc[IZ] >> 1u) == lcp[IZ] );
    DYABLO_ASSERT_KOKKOS_DEBUG( cond, "Inconsistency in Child/Parent logical coords" );
  });

  return true;
}
/**
 * @brief Verify access to neighbors cells.
 * 
 * This method iterates over all leaf and intermediate cells in the data 
 * structure and, attempts to 
 * retrieve their neighbors cell index. The purpose is primarily to check that 
 * neighboring indexing works correctly without errors. No actual data modification 
 * occurs.
 * 
 * @return Always returns true, indicating completion of the check.
 */
template<class Theory_impl>
bool Multigrid<Theory_impl>::check_neighbors()
{
  const auto iter_space = pdata->Ufulltree.getShape();
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  foreach_cell.foreach_cell( "Test octs", iter_space,
    KOKKOS_LAMBDA( const CellIndex& iCell )
  {
    ForeachCell::SearchMode_intermediates search_neighbor(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::INVALID);
    for (int8_t ix(-1); ix <= 1; ++ix)
    for (int8_t iy(-1); iy <= 1; ++iy)
    for (int8_t iz(-1); iz <= 1; ++iz)
    {
      CellIndex::offset_t offset = {ix, iy, iz};
      [[maybe_unused]] CellIndex iCell_n = iCell.getNeighbor(offset, search_neighbor);
    }
  });
  return true;
}
/**
 * @brief Compute and initialize the multigrid mask field over specified levels.
 * 
 * This method sets up the mask values used in the multigrid solver for all relevant
 * grid levels between `level_min` and `level_max`. It initializes mask values on 
 * leaf and intermediate cells, including ghost cells, to support multigrid operations.
 * 
 * The mask is initialized differently for MPI and non-MPI levels, accounting for
 * domain decomposition. The method also performs accumulation and reduction steps
 * across the grid hierarchy to propagate mask values upward through the grid levels.
 * Finally, it manages ghost cell communication to synchronize mask values across MPI ranks.
 * 
 * @param U_               The user data object containing solution fields.
 * @param level_min        The minimum grid level on which to compute the mask.
 * @param level_max        The maximum grid level on which to compute the mask.
 * @param ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::compute_mask(UserData& U_, UniformGrid& uniform_grids, const level_t level_min, const level_t level_max, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels)
{
  auto U = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  auto& amr_mesh = foreach_cell.get_amr_mesh();
  const level_t level_coarse = amr_mesh.get_level_min();
  const level_t level_min_amrgrid = (level_min < level_coarse) ? level_coarse : level_min;
  const MpiComm& mpi_comm = amr_mesh.getMpiComm();
  constexpr bool without_mask_filter = false; // No mask yet. 

  // Initialise mask for leaves to -1
  constexpr bool with_leaves_local = true;
  constexpr bool with_leaves_ghost = true;
  constexpr bool without_intermediates_local = false;
  constexpr bool without_intermediates_ghost = false;
  ForeachCell::IterationSpace_fullArray_impl<with_leaves_local, with_leaves_ghost, without_intermediates_local, without_intermediates_ghost> iter_space_leaves(pdata->U.getShape());
  foreach_cell.foreach_cell("Gravity_mg::construct_force_field", iter_space_leaves, 
    KOKKOS_LAMBDA(const CellIndex& iCell)
  { 
    U.at(iCell, Imask)= -1.;
  });
  // Initialise mask on fine level to 1
  multigrid_utils::fill_fields<Target::ALL>(foreach_cell, U, level_max, iterationspace_levels, kokkos_array<int>(Imask), kokkos_array<real_t>(1));
  // Initialise mask on first correction level (mask_leaf = -1, mask_intermediate = 1)
  multigrid_utils::fill_fields<Target::INTERMEDIATES>(foreach_cell, U, level_max-1, iterationspace_levels, kokkos_array<int>(Imask), kokkos_array<real_t>(1));

  // Compute mask on AMR levels
  for (level_t level = level_max - 2; level >= level_min_amrgrid; level--)
  {
    // No need to communicate level_max-1 because we already filled the ghosts with 1 and -1 for intermediates and leaves
    multigrid_utils::restriction_from_parents<Target::INTERMEDIATES_LOCAL, without_mask_filter>(foreach_cell, U, level, iterationspace_levels, kokkos_array<int>(Imask), kokkos_array<int>(Imask));
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(U_, level, {"mask"}, ghost_comms, subset_levels, mpi_comm);
  }

  // Compute mask on uniform grids
  if (level_min < level_coarse)
  {
    const level_t level_diff = level_coarse - level_min;
    restrict_to_uniform_grid<without_mask_filter>(uniform_grids, iterationspace_levels, kokkos_array<int>(Mask), kokkos_array<int>(Imask));
    for (level_t ilevel_diff = 1; ilevel_diff < level_diff; ilevel_diff++)
      uniform_grids.restriction<without_mask_filter, Mask, Mask>(uniform_grids.get_level_max() - ilevel_diff);
  }
}
/**
 * @brief Interpolates all the contributions at a fine-coarse grid boundary using coarser neighbors.
 *
 * @param[in] level The multigrid level at which we compute the transition.
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::compute_coarse_fine_transition(level_t level, IterationSpace_levels& iterationspace_levels)
{
  auto& U = pdata->U;
  const auto iter_space = U.getShape();
  ForeachCell& foreach_cell = pdata->foreach_cell;
  constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  constexpr bool with_leaves_local = true;
  constexpr bool without_intermediates_local = false;
  constexpr bool without_leaves_ghost = false;
  constexpr bool without_intermediates_ghost = false;
  constexpr int BIGGER_CELL = CellIndex::INVALID;

  const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, without_intermediates_local, without_intermediates_ghost>(level, iter_space);
  foreach_cell.foreach_cell( "Gravity_mg::compute_coarse_fine_transition", iter_space_level,
    KOKKOS_LAMBDA(const CellIndex& iCell)
  { 
    ForeachCell::SearchMode_intermediates search_neighbor(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::INVALID);
    for (ComponentIndex3D dir: {IX, IY, IZ})
    for (int16_t side : {-1, +1})
    {
      CellIndex::offset_t offset = {}; offset[dir] = side;
      const CellIndex iCell_n = iCell.getNeighbor( offset, search_neighbor); // TODO: We already have iCell and iCell_n to interface, just need to compute 6 other neighbours, not 8!
      if (BIGGER_CELL == iCell_n.status) 
        U.at(iCell, IP[dir]) = multigrid_utils::cic_interface_kernel(U, level, iCell, lmesh, offset);
    }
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
 */
template<class Theory_impl>
template<KernelMode kernel_mode>
void Multigrid<Theory_impl>::residual(const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  static_assert(kernel_mode < KernelMode::COUNT, "KernelMode only supports 'UNIFORM', 'AMR' or 'MASKED_UNIFORM'");

  auto& U = pdata->U;
  auto& Ufulltree = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const auto iter_space = Ufulltree.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool with_leaves_local = true;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_leaves_local = false;
  constexpr bool without_intermediates_local = false;
  constexpr bool without_leaves_ghost = false;
  constexpr bool without_intermediates_ghost = false;

  if constexpr (kernel_mode == KernelMode::UNIFORM)
  {
    const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Residual", iter_space_level,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM>(U, Ufulltree, iCell, size, lmesh, boundarycondition);
      Ufulltree.at(iCell, Iresidual) = Ufulltree.at(iCell, Irhs) - operator_value;
    });
  }
  else if constexpr (kernel_mode == KernelMode::AMR)
  {
    const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, without_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Residual", iter_space_level,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<KernelMode::AMR>(U, Ufulltree, iCell, size, lmesh, boundarycondition);
      U.at(iCell, Iresidual) = U.at(iCell, Irhs) - operator_value;
    });
    const auto iter_space_level_inter = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Residual", iter_space_level_inter,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM>(U, Ufulltree, iCell, size, lmesh, boundarycondition);
      Ufulltree.at(iCell, Iresidual) = Ufulltree.at(iCell, Irhs) - operator_value;
    });
  }
  else if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
  {
    const auto iter_space_level = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Residual", iter_space_level,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t mask = Ufulltree.at(iCell, Imask);
      if (mask <= 0.0) return;
      const real_t operator_value = operator_kernel<KernelMode::MASKED_UNIFORM>(U, Ufulltree, iCell, size, lmesh, boundarycondition, mask);
      Ufulltree.at(iCell, Iresidual) = Ufulltree.at(iCell, Irhs) - operator_value;
    });
  }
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
 * @tparam kernel_mode The kernel mode controlling how the stencil is applied (`UNIFORM`, `AMR`, or `MASKED_UNIFORM`).
 * @param[in] level The multigrid level at which to apply the operator.
 */
template<class Theory_impl>
template<KernelMode kernel_mode>
void Multigrid<Theory_impl>::operator_stencil(const level_t level, IterationSpace_levels& iterationspace_levels) 
{  
  static_assert(kernel_mode < KernelMode::COUNT, "KernelMode only supports 'UNIFORM', 'AMR' or 'MASKED_UNIFORM'");
  
  auto& U = pdata->U;
  auto& Ufulltree = pdata->Ufulltree;
  const auto iter_space = Ufulltree.getShape();
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool with_leaves_local = true;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_leaves_local = false;
  constexpr bool without_intermediates_local = false;
  constexpr bool without_leaves_ghost = false;
  constexpr bool without_intermediates_ghost = false;

  if constexpr (kernel_mode == KernelMode::UNIFORM)
  {
    const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Operator", iter_space_level,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM>(U, Ufulltree, iCell, size, lmesh, boundarycondition);
      Ufulltree.at(iCell, Iresidual) = operator_value;
    });
  }
  else if constexpr (kernel_mode == KernelMode::AMR)
  {
    const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, without_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Operator", iter_space_level,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<KernelMode::AMR>(U, Ufulltree, iCell, size, lmesh, boundarycondition);
      U.at(iCell, Iresidual) = operator_value;
    });
    const auto iter_space_level_inter = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Operator", iter_space_level_inter,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM>(U, Ufulltree, iCell, size, lmesh, boundarycondition);
      Ufulltree.at(iCell, Iresidual) = operator_value;
    });
  }
  else if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
  {
    const auto iter_space_level = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Operator", iter_space_level,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t mask = Ufulltree.at(iCell, Imask);
      if (mask <= 0.) return;
      const real_t operator_value = operator_kernel<KernelMode::MASKED_UNIFORM>(U, Ufulltree, iCell, size, lmesh, boundarycondition, mask);
      Ufulltree.at(iCell, Iresidual) = operator_value;
    });
  }
}
/**
  * @brief Compute the discrete Laplacian at a given cell and level.
  *
  * Evaluates the Laplacian operator for a cell by summing directional
  * second derivatives based on local stencil coefficients and boundary conditions.
  *
  * @tparam kernel_mode The computation mode controlling stencil behavior.

  * @tparam Array_t Array type for field storage.
  * @param[in] U Solution field array.
  * @param[in] level Multigrid level of the computation.
  * @param[in] iCell Cell index where the operator is applied.
  * @param[in] size Grid spacing in each dimension.
  * @param[in] boundarycondition Boundary condition types.
  * @param[in] mask Cell mask (used for intermediate correction).
  * @return Computed Laplacian value.
  */
template<class Theory_impl>
template <KernelMode kernel_mode, typename Array1_t, typename Array2_t>
KOKKOS_INLINE_FUNCTION
real_t Multigrid<Theory_impl>::operator_kernel(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const LightOctree& lmesh, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask) 
{
  real_t result(0.);
  const real_t phi_C = Ufulltree.at(iCell, Isolution);
  for ( ComponentIndex3D dir : {IX,IY,IZ} )
  {
    real_t phi_L(0.), phi_R(0.), f_L(0.), f_C(0.), f_R(0.);
    stencil_kernel<kernel_mode>(U, Ufulltree, phi_L, phi_R, f_L, f_C, f_R, iCell, lmesh, boundarycondition, dir, mask);
    result += (f_L*phi_L + f_C*phi_C + f_R*phi_R) / (size[dir] * size[dir]);
  }
  return result;
}
/**
  * @brief Perform Gauss–Seidel smoothing iterations at a given level.
  *
  * Applies a number of Gauss–Seidel relaxation steps on the solution
  *
  * @tparam kernel_mode Kernel mode defining smoothing behavior.
  * @param[in,out] U_ User data field.
  * @param[in] nIterations Number of smoothing iterations.
  * @param[in] level Multigrid level
  * @param[in] ghost_comm_minimal Minimal ghost communicator for data exchange.
  */
template<class Theory_impl>
template <KernelMode kernel_mode>
void Multigrid<Theory_impl>::smoothing(UserData& U_, const uint32_t nIterations, const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comm, Subset_levels& subset_levels) 
{
  if constexpr (kernel_mode >= KernelMode::COUNT)
    static_assert(kernel_mode < KernelMode::COUNT, "Kernel mode support");  
  
  const MpiComm& mpi_comm = pdata->foreach_cell.get_amr_mesh().getMpiComm();
  constexpr Target target = (KernelMode::MASKED_UNIFORM == kernel_mode) ? Target::INTERMEDIATES_LOCAL : Target::LOCALS;
  for (uint32_t i(0u); i < nIterations; i++) 
  {
    gauss_seidel<kernel_mode>(U_, level, iterationspace_levels, ghost_comm, subset_levels);
    if (i < nIterations - 1u) multigrid_utils::exchange_ghosts_at_level<target>(U_, level, {"solution"}, ghost_comm, subset_levels, mpi_comm);
  }
}
/**
  * @brief Execute one red-black Gauss–Seidel iteration at a given level.
  *
  * Performs one complete Gauss–Seidel sweep, alternating between red and black cells.
  *
  * @tparam kernel_mode Kernel mode controlling the relaxation scheme.
  * @param[in,out] U_ User data field
  * @param[in] level Multigrid level.
  * @param[in] ghost_comm_minimal Ghost communicator for MPI data exchange.
  */
template<class Theory_impl>
template< KernelMode kernel_mode > 
void Multigrid<Theory_impl>::gauss_seidel(UserData& U_, const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comm, Subset_levels& subset_levels)
{

  const MpiComm& mpi_comm = pdata->foreach_cell.get_amr_mesh().getMpiComm();
  constexpr Target target = (KernelMode::MASKED_UNIFORM == kernel_mode) ? Target::INTERMEDIATES_LOCAL : Target::LOCALS;
  constexpr bool is_red = true;
  constexpr bool is_black = false;
  gauss_seidel_color<kernel_mode, is_red>(level, iterationspace_levels);
  multigrid_utils::exchange_ghosts_at_level<target>(U_, level, {"solution"}, ghost_comm, subset_levels, mpi_comm);
  gauss_seidel_color<kernel_mode, is_black>(level, iterationspace_levels); 
}

template <bool is_red, bool leaves, bool intermediates>
class IterationSpace_gauss_seidel_level : protected IterationSpace_subset_impl<leaves, false, intermediates, false>
{
private:
  using CellArray_shape = AMRBlockForeachCell_CellArray_impl::CellArray_shape;
  using Base = IterationSpace_subset_impl<leaves, false, intermediates, false>;

  static CellArray_shape half_shape(const CellArray_shape& full_space)
  {
    CellArray_shape res = full_space;
    res.bx = full_space.bx/2;
    return res;
  }

public:
  IterationSpace_gauss_seidel_level(IterationSpace_levels& it_levels, int level, const CellArray_shape& shape)
  : Base( it_levels.getIterationSpace<leaves, false, intermediates, false>(level, half_shape(shape)) ) 
  {
    DYABLO_ASSERT_HOST_RELEASE( 0 == shape.bx%2, "IterationSpace_gauss_seidel_level doesn't support blocks with odd dimensions" );
    DYABLO_ASSERT_HOST_RELEASE( 0 == shape.by%2, "IterationSpace_gauss_seidel_level doesn't support blocks with odd dimensions" );
    DYABLO_ASSERT_HOST_RELEASE( 0 == shape.bz%2, "IterationSpace_gauss_seidel_level doesn't support blocks with odd dimensions" );
  }

  using Base::iOct_count;
  using Base::bx;
  using Base::by;
  using Base::bz;

  KOKKOS_INLINE_FUNCTION
  CellIndex getCellIndex(uint32_t iOct_in, uint32_t i, uint32_t j, uint32_t k) const
  {
    CellIndex res = Base::getCellIndex(iOct_in, i, j, k);
    res.i = 2 * res.i + (((res.j+res.k)%2) != is_red);
    res.bx *= 2;
    return res;
  }
};


/**
  * @brief Apply a single-color Gauss–Seidel relaxation step.
  *
  * Executes the relaxation for either red or black cells depending on the template
  * parameter. Handles uniform, AMR finest, and intermediate correction modes.
  *
  * @tparam kernel_mode Kernel mode defining stencil behavior.
  * @tparam is_red True for red pass, false for black pass.
  * @param[in] level Multigrid level.
  */
template<class Theory_impl>
template< KernelMode kernel_mode, bool is_red >
void Multigrid<Theory_impl>::gauss_seidel_color(const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  auto& U = pdata->U;
  auto& Ufulltree = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const auto iter_space = Ufulltree.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool with_leaves = true;
  constexpr bool with_intermediates = true;
  constexpr bool without_leaves = false;
  constexpr bool without_intermediates = false;

  if constexpr (KernelMode::UNIFORM == kernel_mode)
  {
    IterationSpace_gauss_seidel_level<is_red, with_leaves, with_intermediates> gs_space_level(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell("Gauss-Seidel", gs_space_level,
      KOKKOS_LAMBDA(const CellIndex& iCell)
    {
      relax_kernel<KernelMode::UNIFORM>(U, Ufulltree, iCell, lmesh, size, boundarycondition);
    });
  }
  else if constexpr (KernelMode::AMR == kernel_mode)
  {
    IterationSpace_gauss_seidel_level<is_red, with_leaves, without_intermediates> gs_space_level_leaves(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell("Gauss-Seidel", gs_space_level_leaves,
      KOKKOS_LAMBDA(const CellIndex& iCell)
    {
      relax_kernel<KernelMode::AMR>(U, Ufulltree, iCell, lmesh, size, boundarycondition);
    });
    IterationSpace_gauss_seidel_level<is_red, without_leaves, with_intermediates> gs_space_level_intermediates(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell("Gauss-Seidel", gs_space_level_intermediates,
      KOKKOS_LAMBDA(const CellIndex& iCell)
    {
      relax_kernel<KernelMode::UNIFORM>(U, Ufulltree, iCell, lmesh, size, boundarycondition);
    });
  }
  else if constexpr (KernelMode::MASKED_UNIFORM == kernel_mode)
  {
    IterationSpace_gauss_seidel_level<is_red, without_leaves, with_intermediates> gs_space_level(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell("Gauss-Seidel", gs_space_level,
      KOKKOS_LAMBDA(const CellIndex& iCell)
    {
      relax_kernel<kernel_mode>(U, Ufulltree, iCell, lmesh, size, boundarycondition);
    });
  }
}
/**
  * @brief Perform local Gauss–Seidel relaxation update for a single cell.
  *
  * Computes the updated solution value using the local stencil and relaxation weight.
  * Supports both leaf and intermediate cells, with mask handling for corrections.
  *
  * @tparam kernel_mode Kernel mode controlling the stencil.
  * @tparam isIntermediate True if operating on intermediate cells.
  * @tparam Array_t Array type for field storage.
  * @param[in,out] U Leaf array.
  * @param[in] level Multigrid level.
  * @param[in] iCell Target cell index.
  * @param[in] size Grid spacing in each direction.
  * @param[in] boundarycondition Boundary condition types.
  */
template<class Theory_impl>
template< KernelMode kernel_mode, typename Array1_t, typename Array2_t > 
KOKKOS_INLINE_FUNCTION
void Multigrid<Theory_impl>::relax_kernel(Array1_t& U, const Array2_t& Ufulltree, const ForeachCell::CellIndex& iCell, const LightOctree& lmesh, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition) 
{
  constexpr real_t w_relax(1.25);
  real_t mask(0.);
  if constexpr (KernelMode::MASKED_UNIFORM == kernel_mode)
  {
    mask = Ufulltree.at(iCell, Imask);
    if (mask <= 0.) return;
  }
  const real_t solution_update = update_kernel<kernel_mode>(U, Ufulltree, iCell, size, lmesh, boundarycondition, mask);
  real_t& solution = Ufulltree.at(iCell, Isolution);
  const real_t solution_diff = solution_update - solution;
  solution += w_relax * solution_diff;
}
/**
  * @brief Compute the updated solution value for a Gauss–Seidel iteration.
  *
  * Evaluates the correction term based on neighboring cell contributions and
  * stencil coefficients, producing the new relaxed value for a given cell.
  *
  * @tparam kernel_mode Kernel mode controlling stencil formulation.
  * @tparam Array_t Array type for field storage.
  * @param[in] U Leaf array.
  * @param[in] level Multigrid level.
  * @param[in] iCell Current cell index.
  * @param[in] size Grid spacing.
  * @param[in] iter_space Grid shape descriptor.
  * @param[in] boundarycondition Boundary condition types.

  * @param[in] mask Mask value.
  * @return Updated solution value for the cell.
  */
template<class Theory_impl>
template <KernelMode kernel_mode, typename Array1_t, typename Array2_t>
KOKKOS_INLINE_FUNCTION
real_t Multigrid<Theory_impl>::update_kernel(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const LightOctree& lmesh, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask) 
{
  real_t neighbors(0.), stencil_diag_coeff(0.);
  for ( ComponentIndex3D dir : {IX,IY,IZ} )
  {
    real_t phi_L(0.), phi_R(0.), f_L(0.), f_C(0.), f_R(0.);
    stencil_kernel<kernel_mode>(U, Ufulltree, phi_L, phi_R, f_L, f_C, f_R, iCell, lmesh, boundarycondition, dir, mask);
    const real_t invh2 = 1.0 / (size[dir] * size[dir]);
    neighbors += (f_L*phi_L + f_R*phi_R) * invh2;
    stencil_diag_coeff += f_C * invh2;
  }
  const real_t rhs = Ufulltree.at(iCell, Irhs);
  return (rhs - neighbors) / stencil_diag_coeff;
}
/**
  * @brief Compute stencil coefficients and neighbor values for a cell.
  *
  * Fills left/right field values and stencil coefficients based on the
  * current kernel mode, handling uniform, nonuniform, and correction cases.
  *
  * @tparam kernel_mode Kernel mode controlling stencil construction.
  * @tparam Array_t Array type for field storage.
  * @param[out] phi_L Left neighbor field value.
  * @param[out] phi_R Right neighbor field value.
  * @param[out] f_L Left stencil coefficient.
  * @param[out] f_C Center stencil coefficient.
  * @param[out] f_R Right stencil coefficient.
  * @param[in] U Primary field array.
  * @param[in] level Multigrid level.
  * @param[in] iCell Cell index.
  * @param[in] boundarycondition Boundary condition types.
  * @param[in] dir Direction of the stencil.
  * @param[in] mask Mask value (used in correction mode).
  */
template<class Theory_impl>
template <KernelMode kernel_mode, typename Array1_t, typename Array2_t>
KOKKOS_INLINE_FUNCTION
void Multigrid<Theory_impl>::stencil_kernel(const Array1_t& U, const Array2_t& Ufulltree, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R, const CellIndex& iCell, const LightOctree& lmesh, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const ComponentIndex3D dir, const real_t mask) 
{
  ForeachCell::SearchMode_intermediates search_neighbor(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::INVALID);
  CellIndex::offset_t offset = {}; offset[dir] = -1;
  const CellIndex iCell_L = iCell.getNeighbor(offset, search_neighbor);
  offset[dir] = 1;
  const CellIndex iCell_R = iCell.getNeighbor(offset, search_neighbor);
  DYABLO_ASSERT_KOKKOS_DEBUG( iCell_L.level_diff() >= 0, "Cannot have smaller neighbor" );
  DYABLO_ASSERT_KOKKOS_DEBUG( iCell_R.level_diff() >= 0, "Cannot have smaller neighbor" );
  if constexpr (kernel_mode == KernelMode::UNIFORM)
  { 
    stencil_kernel_uniform(Ufulltree, iCell_L, iCell_R, phi_L, phi_R, f_L, f_C, f_R);
  }
  if constexpr (kernel_mode == KernelMode::AMR)
  {
    stencil_kernel_amr(U, Ufulltree, iCell, iCell_L, iCell_R, phi_L, phi_R, f_L, f_C, f_R, dir);
  }
  else if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
  {
    stencil_kernel_masked_uniform(Ufulltree, mask, iCell_L, iCell_R, phi_L, phi_R, f_L, f_C, f_R);
  }
  if ( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0;
  if ( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0;
}

template<class Theory_impl>
template <typename Array_t>
KOKKOS_INLINE_FUNCTION
void Multigrid<Theory_impl>::stencil_kernel_uniform(const Array_t& Ufulltree, const CellIndex& iCell_L, const CellIndex& iCell_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R) 
{
  const auto coeff = Theory_impl::uniform_stencil_coeff();
  f_L = coeff[IX]; f_C = coeff[IY]; f_R = coeff[IZ];
  phi_L = Ufulltree.at(iCell_L, Isolution);
  phi_R = Ufulltree.at(iCell_R, Isolution);
}

template<class Theory_impl>
template <typename Array1_t, typename Array2_t>
KOKKOS_INLINE_FUNCTION
void Multigrid<Theory_impl>::stencil_kernel_amr(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const CellIndex& iCell_L, const CellIndex& iCell_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R, const ComponentIndex3D dir) 
{
  constexpr int BIGGER_CELL = CellIndex::INVALID;
  constexpr bool CoarserOnLeft = true;
  constexpr bool CoarserOnRight = false;
  constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};
  if (BIGGER_CELL == iCell_L.status)
  {
    const auto coeff = Theory_impl::template nonuniform_stencil_coeff<CoarserOnLeft>();
    f_L = coeff[IX]; f_C = coeff[IY]; f_R = coeff[IZ];
    phi_L = U.at(iCell, IP[dir]);
    phi_R = Ufulltree.at(iCell_R, Isolution);
  }
  else if (BIGGER_CELL == iCell_R.status)
  {
    const auto coeff = Theory_impl::template nonuniform_stencil_coeff<CoarserOnRight>();
    f_L = coeff[IX]; f_C = coeff[IY]; f_R = coeff[IZ];
    phi_L = Ufulltree.at(iCell_L, Isolution);
    phi_R = U.at(iCell, IP[dir]);
  }
  else
  {
    stencil_kernel_uniform(Ufulltree, iCell_L, iCell_R, phi_L, phi_R, f_L, f_C, f_R);
  }
}

template<class Theory_impl>
template <typename Array_t>
KOKKOS_INLINE_FUNCTION
void Multigrid<Theory_impl>::stencil_kernel_masked_uniform(const Array_t& Ufulltree, const real_t mask, const CellIndex& iCell_L, const CellIndex& iCell_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R) 
{
  constexpr bool CoarserOnLeft = true;
  constexpr bool CoarserOnRight = false;
  real_t a(1.), b(1.);
  if (!iCell_L.iOct.isIntermediate) // TODO: Really useful? Would give same result as computing mask values
  {
    const auto coeff = Theory_impl::template nonuniform_stencil_coeff<CoarserOnLeft>();
    f_L = coeff[IX]; f_C = coeff[IY]; f_R = coeff[IZ];
    phi_L = 0.0;
    phi_R = Ufulltree.at(iCell_R, Isolution);
  }
  else if (!iCell_R.iOct.isIntermediate)
  {
    const auto coeff = Theory_impl::template nonuniform_stencil_coeff<CoarserOnRight>();
    f_L = coeff[IX]; f_C = coeff[IY]; f_R = coeff[IZ];
    phi_L = Ufulltree.at(iCell_L, Isolution);
    phi_R = 0.0;
  }
  else
  {
    const real_t neighbor_mask_L = Ufulltree.at(iCell_L, Imask);
    const real_t neighbor_mask_R = Ufulltree.at(iCell_R, Imask);
    if (neighbor_mask_L <= 0.) 
    {
      a = mask / (mask - neighbor_mask_L);
      phi_L = 0.0;
    } //else if (neighbor_mask_L < 1) a = 1;  // First-order reconstruction 
    else 
    {
      a = 1.0;
      phi_L = Ufulltree.at(iCell_L, Isolution);
    }
    if (neighbor_mask_R <= 0.) 
    {
      b = mask / (mask - neighbor_mask_R);
      phi_R = 0.0;
    } //else if (neighbor_mask_R < 1) b = 1;  // First-order reconstruction 
    else 
    {
      b = 1.0;
      phi_R = Ufulltree.at(iCell_R, Isolution);
    }
    const auto coeff = Theory_impl::asymmetric_stencil_coeff(a, b);
    f_L = coeff[IX]; f_C = coeff[IY]; f_R = coeff[IZ];
  }
}

} //namespace dyablo
