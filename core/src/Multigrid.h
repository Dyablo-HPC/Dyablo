#pragma once

#include <memory>

#include <Kokkos_Core.hpp>
#include "amr/LightOctree.h"
#include "mpi/GhostCommunicator.h"
#include "gravity/GravitySolver_base.h"
#include "mpi/GhostCommunicator_Subset_levels.hpp"
#include "foreach_cell/IterationSpace_levels.hpp"
#include "foreach_cell/ForeachCell_utils.h"
#include "user_data/FieldAccessor.h"


/*
  Within Multigrid, boundary conditions are either periodic or Dirichlet with value 0.
*/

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
using real_u_t = real_t; // Floating point type for the uniform grid.
using UniformView_t = Kokkos::View<real_u_t****, Kokkos::LayoutLeft>;

enum VarIndex_uniform{Sol,Res,Rhs,Mask,COUNT_uniform};
enum class CoarseGridMPI {Replicated, Distributed, NodeAgglomerated, SpatiallyAgglomerated };
class UniformGrid {
public:
  static constexpr auto mpi_strategy = CoarseGridMPI::Replicated;
  static constexpr int level_min = 2; // Minimum supported level
  static constexpr uint8_t max_tmp_fields = 2; // Maximum number of fields which can be transfered at once to the Uniform grid
  std::vector<int> ntasks_per_level;
  UniformGrid() = default;
  UniformGrid(const level_t level_coarse, const Shape_t& iter_space, const Kokkos::Array<bool, 3> periodic, const real_u_t xmin, const real_u_t xmax, const real_u_t ymin, const real_u_t ymax, const real_u_t zmin, const real_u_t zmax)
   : periodic(periodic), xmin(xmin), xmax(xmax), ymin(ymin), ymax(ymax), zmin(zmin), zmax(zmax)
  {
    const uint32_t bx = iter_space.bx;
    DYABLO_ASSERT_HOST_DEBUG( bx % 2 == 0, "bx should be even" );
    DYABLO_ASSERT_HOST_DEBUG( bx == iter_space.by, "bx should be equal to by" );
    DYABLO_ASSERT_HOST_DEBUG( bx == iter_space.bz, "bx should be equal to bz" );
    this->level_max = level_coarse + Kokkos::log2( bx ) - 1;
    DYABLO_ASSERT_HOST_DEBUG( level_max >= 2, "Max level of Uniform grid cannot be smaller than 2." );
    const uint32_t ncells_tot = 1 << (3*level_max);
    Kokkos::View<uint32_t*> tmp_indices("recv_indices", ncells_tot);
    Kokkos::View<real_u_t*> tmp_cells("recv_cells", ncells_tot*max_tmp_fields);

    // MPI Ranks
    constexpr int level_nompi = 3; // TODO: Should be given by parameter file. Set to level=5, meaning 32^3 for the moment
    int mpi_size = GlobalMpiSession::get_comm_world().MPI_Comm_size();
    int mpi_rank = GlobalMpiSession::get_comm_world().MPI_Comm_rank();
    int logsize = std::log2(mpi_size) / 3.;
    int nranks_level_max = 1 << (3*logsize);

    /* if (mpi_rank >= nranks_level_max)
      return; */

    std::vector<int> ntasks_per_level(level_max + 1);
    std::vector<std::array<int,27>> send_sizes(level_max + 1);
    std::vector<Kokkos::Array<int, 27>> send_offsets(level_max + 1);
    std::vector<std::array<int,27>> neighbouring_ranks_per_level(level_max + 1);
    for (level_t level = 0; level <= level_max; level++)
    {
      if (mpi_strategy == CoarseGridMPI::Replicated)
        ntasks_per_level[level] = 1;
      else
      {
        if (level <= level_nompi)
          ntasks_per_level[level] = 1;
        else
          ntasks_per_level[level] = nranks_level_max; // TODO: Change nranks as a function of work load per GPU
      }
    }
    this->ntasks_per_level = ntasks_per_level;

    // Neighbours
    if (mpi_strategy != CoarseGridMPI::Replicated)
    {
      int dim = 3;
      uint32_t ix = morton_extract_coord<IX>(dim, mpi_rank);
      uint32_t iy = morton_extract_coord<IY>(dim, mpi_rank);
      uint32_t iz = morton_extract_coord<IZ>(dim, mpi_rank);
      if (mpi_rank >= nranks_level_max)
      {
        for (level_t level = level_nompi + 1; level <= level_max; level++)
        {
          int nranks_1d = std::cbrt(ntasks_per_level[level]);
          for (int dz = -1; dz <= 1; dz++)
          for (int dy = -1; dy <= 1; dy++)
          for (int dx = -1; dx <= 1; dx++)
          {
            int ix_n = (ix + dx ) % nranks_1d;
            int iy_n = (iy + dy ) % nranks_1d;
            int iz_n = (iz + dz ) % nranks_1d;
            int rank_n = compute_morton_key(ix_n, iy_n, iz_n);
            neighbouring_ranks_per_level[level][(dz+1)*9 + (dy+1)*3 + (dx+1)] = rank_n;
          }
        }
      }
      this->neighbouring_ranks_per_level = neighbouring_ranks_per_level;
    }

    // Unigrid
    std::vector<UniformView_t> uniform_grids(this->level_max + 1);
    constexpr real_u_t minus_one = -1.;
    
    for (level_t level = 0; level <= level_max; level++)
    {
      uint32_t nCells_1d = 1 << level;
      if (ntasks_per_level[level] > 1)
        nCells_1d = nCells_1d/std::cbrt(ntasks_per_level[level]) + 1;

      uniform_grids[level] = UniformView_t("cell_fields", nCells_1d, nCells_1d, nCells_1d, VarIndex_uniform::COUNT_uniform );
      auto mask_view = Kokkos::subview(uniform_grids[level], Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL(), std::make_pair(uint8_t(Mask), uint8_t(Mask+1)));
      Kokkos::deep_copy(mask_view, minus_one);
      if (mpi_rank == 0) printf("UniformGrid: Level %d ncells_1d %d ntasks %d\n", level, nCells_1d, ntasks_per_level[level]);
    }
    this->uniform_grids = uniform_grids;
    this->tmp_indices = tmp_indices;
    this->tmp_cells = tmp_cells;

    // Fill ghost views
    // Create vector of view/array to keep data
    if (mpi_strategy == CoarseGridMPI::Replicated)
      return;
    
    for (level_t level = level_nompi + 1; level <= level_max; level++)
    {
      const int tasks = ntasks_per_level[level];
      if (mpi_rank >= tasks)
        continue;
      const uint32_t N = 1 << level;

      for (int dz = -1; dz <= 1; dz++)
      for (int dy = -1; dy <= 1; dy++)
      for (int dx = -1; dx <= 1; dx++)
      {
        const int index_neighbor = (dz+1)*9 + (dy+1)*3 + (dx+1);
        const int adx = std::abs(dx), ady = std::abs(dy), adz = std::abs(dz); 
        if (adx + ady + adz == 0)
          send_sizes[level][index_neighbor] = 0;
        else if (adx + ady + adz == 1)
          send_sizes[level][index_neighbor] = N*N;
        else if (adx + ady + adz == 2)
          send_sizes[level][index_neighbor] = N;
        else if (adx + ady + adz == 3)
          send_sizes[level][index_neighbor] = 1;
      }
      std::exclusive_scan(send_sizes[level].begin(), send_sizes[level].end(), send_offsets[level].begin(), 0);
      const uint32_t Np1 = N + 1;
      Kokkos::View<uint32_t*> tmp_indices_faces("tmp_indices_faces", 6*N*N);
      Kokkos::View<uint32_t*> tmp_indices_edges("tmp_indices_edges", 12*N);
      
      Kokkos::Array<uint32_t,8> tmp_indices_corners = {
        0,  // (x = 0, y = 0, z = 0)
        Np1, // (x = 1, y = 0, z = 0)
        Np1*Np1, // (x = 0, y = 1, z = 0)
        Np1*(Np1+1), // (x = 1, y = 1, z = 0)
        Np1*(Np1*Np1 - (Np1 + 1)), // (x = 0, y = 0, z = 1)
        Np1*Np1*(Np1 - 1), // (x = 1, y = 0, z = 1)
        Np1*(Np1*Np1 - 1), // (x = 0, y = 1, z = 1)
        Np1*Np1*Np1 // (x = 1, y = 1, z = 1)
      };
    }
    this->send_sizes = send_sizes;
    this->send_offsets = send_offsets;
    // tmp_indices_faces, tmp_indices_corners, tmp_indices_edges
    // TODO: separate red/black faces. Add non-periodic

  };
  ~UniformGrid() = default;

  template<int Index>
  Kokkos::View<real_u_t*> send_buffer_faces(const int level)
  {
    const int N = 1 << level;
    auto grid = this->uniform_grids[level];
    auto tmp_cells = this->tmp_cells;
    Kokkos::parallel_for("Residual", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N, N, 6}),
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t face)
    { 
      int x, y, z;

      switch (face) {
      case 0: x = 1; y = i + 1; z = j + 1; break;
      case 1: x = N; y = i + 1; z = j + 1; break;
      case 2: x = i + 1; y = 1; z = j + 1; break;
      case 3: x = i + 1; y = N; z = j + 1; break;
      case 4: x = i + 1; y = j + 1; z = 1; break;
      case 5: x = i + 1; y = j + 1; z = N; break;
      }

      tmp_cells[face * N * N + i + j * N] = grid(x, y, z, Index);
    });
    return tmp_cells;
  }

  template<int Index>
  void exchange_faces(const int level)
  {
    //const int ncells_1d = 1 << level;
    //auto send_buffer_faces = send_buffer_faces<Index>(level);
  }

  template<int Index>
  void gather(const int level)
  {
    // Gather data from 8 ranks into 1 with exact data locality (no ghosts).    
  }

  template<int Index>
  void scatter(const int level)
  {
    // Scatter data from 1 rank into 8, accounting for ghosts, therefore needs overlap.  
  }

  template<int Index>
  Kokkos::View<real_u_t*> send_buffer_faces(const int level)
  {
    const int N = 2 << level;
    auto grid = this->uniform_grids[level];
    auto tmp_cells = this->tmp_cells;
    Kokkos::parallel_for("Residual", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N, N, 6}),
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t face)
    { 
      int x, y, z;

      switch (face) {
      case 0: x = 1; y = i + 1; z = j + 1; break;
      case 1: x = N; y = i + 1; z = j + 1; break;
      case 2: x = i + 1; y = 1; z = j + 1; break;
      case 3: x = i + 1; y = N; z = j + 1; break;
      case 4: x = i + 1; y = j + 1; z = 1; break;
      case 5: x = i + 1; y = j + 1; z = N; break;
      }

      tmp_cells[face * N * N + i + j * N] = grid(x, y, z, Index);
    });
    return tmp_cells;
  }

  template<int Index>
  void exchange_faces(const int level)
  {
    const int ncells_1d = 2 << level;
    auto send_buffer_faces = send_buffer_faces<Index>(level);
  }

  template<int Index>
  void gather(const int level)
  {
    // Gather data from 8 ranks into 1 with exact data locality (no ghosts).    
  }

  template<int Index>
  void scatter(const int level)
  {
    // Scatter data from 1 rank into 8, accounting for ghosts, therefore needs overlap.  
  }

  template<KernelMode kernel_mode>
  void V_cycle(const uint32_t Npre, const uint32_t Npost, const int level_diff = -1)
  {
    static_assert((kernel_mode == KernelMode::UNIFORM) || (kernel_mode == KernelMode::MASKED_UNIFORM), "UniformGrid V cycles should be used with 'UNIFORM' or 'MASKED_UNIFORM' modes");
    const level_t level_min = (kernel_mode == KernelMode::UNIFORM) ? this->level_min :
                              std::max(this->level_min, this->level_max - level_diff + 1);
    V_cycle_flat<kernel_mode>(Npre, Npost, this->level_max, level_min);
  };

  template<KernelMode kernel_mode>
  void V_cycle_flat(const uint32_t Npre, const uint32_t Npost, const level_t level_max, const level_t level_min)
  {
    DYABLO_ASSERT_HOST_RELEASE( level_max >= this->level_min, "Cell level must be at least "+std::to_string(level_min)+" to enter a V cycle" );
    constexpr bool mask_filter = (kernel_mode == KernelMode::MASKED_UNIFORM);
    const auto ntasks = this->ntasks_per_level;
    constexpr bool zero_initialise = true;

    // Fine to coarse sweep
    for (level_t level = level_max; level > level_min; level--)
    {
      smoothing<kernel_mode, zero_initialise>(level, Npre);
      residual<kernel_mode>(level);
      restriction<mask_filter, Rhs, Res>(level - 1);

      if (ntasks[level] != ntasks[level - 1])
        gather<Rhs>(level - 1);
    } 

    // Compute coarsest solve
    smoothing<kernel_mode, zero_initialise>(level_min, Npre);

    // Coarse to fine sweep
    for (level_t level = level_min + 1; level <= level_max; level++)
    {
      if (ntasks[level] != ntasks[level - 1])
        scatter<Sol>(level-1);

      prolongation<mask_filter>(level);
      smoothing<kernel_mode>(level, Npost);
    }
  };

  Kokkos::Array<bool,3> getPeriodic() const
  {
    return this->periodic;
  }

  UniformView_t at_level(level_t level) const
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    return this->uniform_grids[level];
  }

  Kokkos::View<uint32_t*> get_tmp_indices(const uint32_t ncells_recv) const
  {
    DYABLO_ASSERT_KOKKOS_DEBUG(ncells_recv <= this->tmp_indices.size(), "Cannot require more than grid size");
    return Kokkos::subview(this->tmp_indices, std::make_pair(0u, ncells_recv));
  }
  
  template<uint32_t N>
  Kokkos::View<real_u_t*> get_tmp_cells(const uint32_t ncells_recv) const
  {
    static_assert(N <= max_tmp_fields, "No more than two fields can be stored in temporary grid");
    DYABLO_ASSERT_KOKKOS_DEBUG(ncells_recv <= this->tmp_indices.size(), "Cannot require more than grid size");
    return Kokkos::subview(this->tmp_cells, std::make_pair(0u, ncells_recv*N));
  }

  template <typename Function, typename... Reducer_t>
  void reduce_cell(const std::string& kernel_name, const int level, const Function& f, const Reducer_t&... reducer) const
  {
    const int ntasks = this->ntasks_per_level[level];
    if (ntasks == 1)
      reduce_cell<false>(kernel_name, level, f, reducer...);
    else
      reduce_cell<true>(kernel_name, level, f, reducer...);
  }

  template <typename Function>
  void foreach_cell(const std::string& kernel_name, const int level, const Function& f) const
  {
    const int ntasks = this->ntasks_per_level[level];
    if (ntasks == 1)
      foreach_cell<false>(kernel_name, level, f);
    else
      foreach_cell<true>(kernel_name, level, f);
  }

  template <bool is_red, typename Function>
  void foreach_gauss_seidel(const std::string& kernel_name, const int level, const Function& f) const
  {
    const int ntasks = this->ntasks_per_level[level];
    if (ntasks == 1)
      foreach_gauss_seidel<is_red, false>(kernel_name, level, f);
    else
      foreach_gauss_seidel<is_red, true>(kernel_name, level, f);
  }

  template <bool has_ghosts, typename Function, typename... Reducer_t>
  void reduce_cell(const std::string& kernel_name, const int level, const Function& f, const Reducer_t&... reducer) const
  {
    const size_t N = 1 << level;
    Kokkos::parallel_reduce( kernel_name, 
      Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N, N, N}),
      KOKKOS_LAMBDA( const size_t i, const size_t j, const size_t k, typename Reducer_t::value_type&... update )
    {
      f( i + has_ghosts, j + has_ghosts, k + has_ghosts, update... );
    }, reducer...);
  }

  template <bool has_ghosts, typename Function>
  void foreach_cell(const std::string& kernel_name, const int level, const Function& f) const
  {
    const size_t N = 1 << level;
    Kokkos::parallel_for(kernel_name, Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N, N, N}),
      KOKKOS_CLASS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      f( i + has_ghosts, j + has_ghosts, k + has_ghosts );
    });
  }

  template <bool has_ghosts, typename Function>
  void foreach_cell_interior(const std::string& kernel_name, const int level, const Function& f) const
  {
    const size_t N = 1 << level;
    const size_t M = N - 2; // size of update region
    Kokkos::parallel_for(kernel_name, Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {M, M, M}),
      KOKKOS_CLASS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      f( i + 1 + has_ghosts, j + 1 + has_ghosts, k + 1 + has_ghosts );
    });
  }

  template <bool has_ghosts, typename Function>
  void foreach_cell_exterior(const std::string& kernel_name, const int level, const Function& f) const
  {
    const size_t N = 1 << level;
    const int M = N - 2; // size of interior region
    const int n_xfaces = 2*M*M;
    const int n_yfaces = 2*N*M;
    const int n_zfaces = 2*N*N;
    const int n_tot = n_xfaces + n_yfaces + n_zfaces;
    
    Kokkos::parallel_for(kernel_name, n_tot,
      KOKKOS_LAMBDA(int index)
    { 
      int i,j,k;
      
      if (index < n_xfaces) // X face
      {
        const int face = index / (M*M);
        index = index % (M*M);
        i = face*(N-1);
        k = index / M;
        j = index - k*M + 1;
        k += 1;
      }
      else if (index < (n_xfaces + n_yfaces)) // Y face
      {
        index -= n_xfaces;
        const int face = index / (N*M);
        index = index % (N*M);
        j = face*(N-1);
        k = (index / N);
        i = index - k*N;
        k += 1;
      }
      else // Z face
      {
        index -= n_xfaces + n_yfaces;
        const int face = index / (N*N);
        index = index % (N*N);
        k = face*(N-1);
        j = (index / N);
        i = index - j*N;
      }
      f( i + has_ghosts, j + has_ghosts, k + has_ghosts );
    });
  }

  template <bool is_red, bool has_ghosts, typename Function>
  void foreach_gauss_seidel(const std::string& kernel_name, const int level, const Function& f) const
  {
    const int N = 1 << level;
    Kokkos::parallel_for(kernel_name, Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N/2, N, N}),
      KOKKOS_LAMBDA(int i, const int j, const int k)
    { 
      const int parity = ((j + k) & 1);
      if constexpr (is_red)
        i = 2 * i + 1 - parity;
      else
        i = 2 * i + parity;
      f( i + has_ghosts, j + has_ghosts, k + has_ghosts );
    });
  }
  template <bool is_red, bool has_ghosts, typename Function>
  void foreach_gauss_seidel_interior(const std::string& kernel_name, const int level, const Function& f) const
  {
    const int N = 1 << level;
    const int M = N - 2; // size of update region
    Kokkos::parallel_for(kernel_name, Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {M/2, M, M}),
      KOKKOS_LAMBDA(int i, const int j, const int k)
    { 
      const int parity = ((j + k) & 1);
      if constexpr (!is_red) // In 3D, interior colouring is opposite of full cube.
        i = 2 * i + 1 - parity;
      else
        i = 2 * i + parity;
      f( i + 1 + has_ghosts, j + 1 + has_ghosts, k + 1 + has_ghosts );
    });
  }

  template <bool is_red, bool has_ghosts, typename Function>
  void foreach_gauss_seidel_exterior(const std::string& kernel_name, const int level, const Function& f) const
  {
    const size_t N = 1 << level;
    const int M = N - 2; // size of interior region
    const int n_xfaces = 2*M*M;
    const int n_yfaces = 2*N*M;
    const int n_zfaces = 2*N*N;
    const int n_tot = n_xfaces + n_yfaces + n_zfaces;
    
    Kokkos::parallel_for(kernel_name, n_tot/2,
      KOKKOS_LAMBDA(int index)
    { 
      index *= 2;
      int i,j,k;
      
      if (index < n_xfaces) // X face
      {
        const int face = index / (M*M);
        index = index % (M*M);
        i = face*(N-1);
        k = index / M;
        j = index - k*M;
        k += 1;
        const int parity = ((i + k) & 1);
        if constexpr (!is_red)
          j += 2 - parity;
        else
          j += 1 + parity;
      }
      else if (index < (n_xfaces + n_yfaces)) // Y face
      {
        index -= n_xfaces;
        const int face = index / (N*M);
        index = index % (N*M);
        j = face*(N-1);
        k = index / N;
        i = index - k*N;
        k += 1;
        const int parity = ((j + k) & 1);
        if constexpr (is_red)
          i += 1 - parity;
        else
          i += parity;
      }
      else // Z face
      {
        index -= n_xfaces + n_yfaces;
        const int face = index / (N*N);
        index = index % (N*N);
        k = face*(N-1);
        j = index / N;
        i = index - j*N;
        const int parity = ((k + j) & 1);
        if constexpr (is_red)
          i += 1 - parity;
        else
          i += parity;
      }
      f( i + has_ghosts, j + has_ghosts, k + has_ghosts );
    });
  }

  template <typename Integer_t, size_t N>
  void fill_fields(const level_t level, const Kokkos::Array<Integer_t, N>& iFields, const Kokkos::Array<real_u_t, N>& values)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Cannot fill fields at levels lower than level_min" );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Cannot fill fields at levels higher than level_max" );
    auto grid = this->uniform_grids[level];
    foreach_cell("Fill field", level,
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      for (size_t n(0); n < N; n++)
        grid(i, j, k, iFields[n]) = values[n];
    });
  }

  template <int Index>
  void zero_initialise(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Cannot fill fields at levels lower than level_min" );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Cannot fill fields at levels higher than level_max" );
    auto grid = this->uniform_grids[level];
    constexpr real_u_t zero = 0;
    Kokkos::deep_copy(Kokkos::subview(grid, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL(), Index), zero);
  }

  template <KernelMode kernel_mode, bool zero_initialise = false>
  void smoothing(const level_t level, const uint32_t Niter)
  {
    DYABLO_ASSERT_HOST_DEBUG( Niter != 0, "Niter should not be equal to zero" );  
    for (uint32_t iter = 0; iter < Niter; iter++)
    {
      if (zero_initialise && iter == 0)
        gauss_seidel<kernel_mode, true>(level);
      else
        gauss_seidel<kernel_mode>(level);
    }
  }

  template <KernelMode kernel_mode>
  void operator_stencil(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    auto grid = this->uniform_grids[level];
    const size_t N = grid.extent(0);
    const Kokkos::Array<real_u_t, 3> size = {
        (this->xmax-this->xmin)/N, 
        (this->ymax-this->ymin)/N, 
        (this->zmax-this->zmin)/N
    };
    const Kokkos::Array<bool, 3> periodic = this->periodic;
    foreach_cell("Fill Operator", level,
      KOKKOS_CLASS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      grid(i, j, k, Res) = operator_kernel<kernel_mode>(grid, {i, j, k}, N, size, periodic);
    });
  }

  template <KernelMode kernel_mode>
  void residual(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    auto grid = this->uniform_grids[level];
    const size_t N = grid.extent(0);
    const Kokkos::Array<real_u_t, 3> size = {
        (this->xmax-this->xmin)/N, 
        (this->ymax-this->ymin)/N, 
        (this->zmax-this->zmin)/N
    };
    const Kokkos::Array<bool, 3> periodic = this->periodic;
    foreach_cell("Residual", level,
      KOKKOS_CLASS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      residual_kernel<kernel_mode>(grid, {i, j, k}, N, size, periodic);
    });
  }

  template <KernelMode kernel_mode>
  KOKKOS_INLINE_FUNCTION
  void residual_kernel(UniformView_t grid, const Kokkos::Array<size_t, 3>& indices, const size_t ncells_1d, const Kokkos::Array<real_u_t, 3>& size, const Kokkos::Array<bool, 3>& periodic) const
  {
    real_u_t mask(0.);
    const size_t i = indices[IX];
    const size_t j = indices[IY];
    const size_t k = indices[IZ];
    if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
    {
      mask = grid(i, j, k, Mask);
      if (mask <= 0.) return;
    }
    const real_u_t operator_value = operator_kernel<kernel_mode>(grid, indices, ncells_1d, size, periodic, mask);
    grid(i, j, k, Res) = grid(i, j, k, Rhs) - operator_value;
  }

  void initialise_lhs_from_rhs(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    auto grid = this->uniform_grids[level];
    const size_t N = grid.extent(0);
    const Kokkos::Array<real_u_t, 3> size = {
        (this->xmax-this->xmin)/N, 
        (this->ymax-this->ymin)/N, 
        (this->zmax-this->zmin)/N
    };
    const real_u_t factor = - 1.0 / (2.0 / (size[IX]*size[IX]) + 2.0 / (size[IY]*size[IY]) + 2.0 / (size[IZ]*size[IZ]));
    //Kokkos::parallel_for("Initialise LHS", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N, N, N}),
    foreach_cell("Initialise LHS", level,
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      grid(i, j, k, Sol) = factor * grid(i, j, k, Rhs);
    });
  }

  real_u_t truncation_norm(const level_t level)
  {
    real_u_t truncation_sqr(0.);
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    const auto grid = this->uniform_grids[level];
    reduce_cell("Compute truncation norm", level,
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t k, real_u_t & update_truncation_sqr)
    { 
      const real_u_t truncation_tmp = grid(i, j, k, Rhs) - grid(i, j, k, Res);
      update_truncation_sqr += truncation_tmp * truncation_tmp;
    }, Kokkos::Sum<real_u_t>(truncation_sqr));

    return Kokkos::sqrt(truncation_sqr);
  }

  template<VarIndex_uniform var_index>
  real_u_t L2_norm(const level_t level)
  {
    real_u_t tmp_sqr(0.);
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    const auto grid = this->uniform_grids[level];
    reduce_cell("Compute Residual norm", level,
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t k, real_u_t & update_tmp_sqr)
    { 
      const real_u_t tmp = grid(i, j, k, var_index);
      update_tmp_sqr += tmp * tmp;
    }, Kokkos::Sum<real_u_t>(tmp_sqr));

    return Kokkos::sqrt(tmp_sqr);
  }

  template<bool mask_filter, VarIndex_uniform Iparent, VarIndex_uniform Ichildren>
  KOKKOS_INLINE_FUNCTION
  void restriction_kernel(UniformView_t grid_coarse, 
    const UniformView_t grid_fine, const size_t i, const size_t j, const size_t k) const
  {
    if constexpr (mask_filter)
    {
      const real_u_t mask = grid_coarse(i, j, k, Mask);
      if (mask <= 0) return;
    }
    
    constexpr real_u_t inv_ns = 1./8.;

    // Find children indices
    const size_t kk = 2*k;
    const size_t jj = 2*j;
    const size_t ii = 2*i;
    real_u_t result(0);
    for (int dk = 0; dk <= 1; dk++)
    for (int dj = 0; dj <= 1; dj++)
    for (int di = 0; di <= 1; di++)
    {
      const size_t ic = ii + di;
      const size_t jc = jj + dj;
      const size_t kc = kk + dk;

      if constexpr (mask_filter)
      {
        const real_u_t mask = grid_fine(ic, jc, kc, Mask);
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
    foreach_cell("Restriction", level,
      KOKKOS_CLASS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      restriction_kernel<mask_filter, Iparent, Ichildren>(grid_coarse, grid_fine, i, j, k);
    });
  }

  template<bool mask_filter>
  KOKKOS_INLINE_FUNCTION
  real_u_t prolongation_kernel(const UniformView_t grid_parent, const UniformIndices_t& child_lc, const size_t ncells_1d, const Kokkos::Array<bool, 3>& periodic) const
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

    real_u_t result(0);
    constexpr real_u_t f0 = 27./64.;
    constexpr real_u_t f1 = 9./64.;
    constexpr real_u_t f2 = 3./64.;
    constexpr real_u_t f3 = 1./64.;
    if constexpr (mask_filter)
    {
      real_u_t mask = grid_parent(i, j, k, Mask);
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
  void prolongation_full_kernel(const UniformView_t grid_coarse, 
    UniformView_t grid_fine, const size_t nbCells_1d_parent, 
    const Kokkos::Array<bool, 3>& periodic,
    const size_t i, const size_t j, const size_t k) const
  {
    if constexpr(mask_filter)
    {
      const real_u_t mask = grid_fine(i, j, k, Mask);
      if (mask <= 0) return;
    }
    grid_fine(i, j, k, Sol) += prolongation_kernel<mask_filter>(grid_coarse, {i, j, k}, nbCells_1d_parent, periodic);
  }

  template<bool mask_filter>
  void prolongation(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    auto grid_fine = this->uniform_grids[level];
    const auto grid_coarse = this->uniform_grids[level-1];
    const size_t nbCells_1d_parent = grid_coarse.extent(0);
    const Kokkos::Array<bool, 3> periodic = this->periodic;
    foreach_cell("Prolongation", level,
      KOKKOS_CLASS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      prolongation_full_kernel<mask_filter>(grid_coarse, grid_fine, nbCells_1d_parent, periodic, i, j, k);
    });
  }

  template<KernelMode kernel_mode, bool zero_initialise, bool is_red>
  void gauss_seidel_colour(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level "+std::to_string(level)+" but min level is "+std::to_string(level_min) );
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level "+std::to_string(level)+" but max level is "+std::to_string(level_max) );
    auto grid = this->uniform_grids[level];
    const size_t N = grid.extent(0);
    const Kokkos::Array<real_u_t, 3> size = {
        (this->xmax-this->xmin)/N, 
        (this->ymax-this->ymin)/N, 
        (this->zmax-this->zmin)/N
    };
    const Kokkos::Array<bool, 3> periodic = this->periodic;
    constexpr int initialiser =   (zero_initialise && is_red) ? 1 
                                : (zero_initialise && !is_red) ? 0
                                : -1;

    foreach_gauss_seidel<is_red>("Gauss-Seidel", level,
      KOKKOS_CLASS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      i *= 2;
      const int parity = ((j + k) % 2);
      if constexpr (is_red)
        i += !parity;
      else
        i += parity;

      relax_kernel<kernel_mode, initialiser>(grid, {i,j,k}, N, size, periodic);
    });
  };

  level_t get_level_max() const { return this->level_max; };
private:
  std::vector<UniformView_t> uniform_grids;
  Kokkos::View<uint32_t*> tmp_indices;
  Kokkos::View<real_u_t*> tmp_cells;
  std::vector<std::array<int,27>> send_sizes;
  std::vector<Kokkos::Array<int, 27>> send_offsets;
  Kokkos::Array<bool,3> periodic;
  real_u_t xmin, xmax, ymin, ymax, zmin, zmax;
  level_t level_max; // Max cell level
  // MPI
  std::vector<std::array<int,27>> neighbouring_ranks_per_level; // Neighbour ranks
  std::vector<Kokkos::View<uint32_t*>> tmp_indices_faces, tmp_indices_edges, tmp_indices_corners;
  // TODO: Find a way to connect the stencils to the theory implementation 
  // without having to rewrite them for each implementation. 
  // Maybe by having a stencil provider in the theory implementation that can be called in the kernels?
  KOKKOS_INLINE_FUNCTION 
  constexpr Kokkos::Array<real_u_t,3> uniform_stencil_coeff() const
  {
    return Kokkos::Array<real_u_t,3>{1.0, -2.0, 1.0};
  };
  template <bool isNonPeriodicOnLeft>
  KOKKOS_INLINE_FUNCTION
  constexpr Kokkos::Array<real_u_t,3> nonuniform_stencil_coeff() const
  {
    return isNonPeriodicOnLeft ?  Kokkos::Array<real_u_t,3>{8.0/3.0, -4.0, 4.0/3.0}
                                : Kokkos::Array<real_u_t,3>{4.0/3.0, -4.0, 8.0/3.0};  // Is Dirichlet on right
  };
  KOKKOS_INLINE_FUNCTION
  const Kokkos::Array<real_u_t,3> asymmetric_stencil_coeff(const real_u_t& a, const real_u_t& b) const
  {
    constexpr real_u_t two = 2.0;
    return Kokkos::Array<real_u_t,3>{ two / (a * (a + b)), 
                                    -two / (a * b),
                                    two / (b * (a + b))};
  };

  template<bool zero_neighbors = false>
  KOKKOS_INLINE_FUNCTION
  void stencil_kernel_uniform(const UniformView_t grid, const UniformIndices_t&  indices, const ComponentIndex3D dir, real_u_t& phi_L, real_u_t& phi_R, real_u_t& f_L, real_u_t& f_C, real_u_t& f_R, const bool is_periodic) const
  {
    const size_t ncells_1d = grid.extent(0);
    UniformIndices_t indices_L = indices;
    UniformIndices_t indices_R = indices;
    indices_L[dir] = (indices[dir] == 0) ? ncells_1d - 1 : indices[dir] - 1;
    indices_R[dir] = (indices[dir] == ncells_1d - 1) ? 0 : indices[dir] + 1;

    if (!is_periodic && indices[dir] == 0)
    {
      constexpr bool nonPeriodicLeft = true;
      const auto coeff = nonuniform_stencil_coeff<nonPeriodicLeft>();
      f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
      if constexpr (zero_neighbors) return;
      phi_L = 0.;
      phi_R = grid(indices_R[IX], indices_R[IY], indices_R[IZ], Sol); 
    }
    else if (!is_periodic && (indices[dir] == (ncells_1d-1)))
    {
      constexpr bool nonPeriodicRight = false;
      const auto coeff = nonuniform_stencil_coeff<nonPeriodicRight>();
      f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
      if constexpr (zero_neighbors) return;
      phi_L = grid(indices_L[IX], indices_L[IY], indices_L[IZ], Sol);
      phi_R = 0.;  
    }
    else
    {
      const auto coeff = uniform_stencil_coeff();
      f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
      if constexpr (zero_neighbors) return;
      phi_L = grid(indices_L[IX], indices_L[IY], indices_L[IZ], Sol);
      phi_R = grid(indices_R[IX], indices_R[IY], indices_R[IZ], Sol); 
    }
  }
  template<bool zero_neighbors = false>
  KOKKOS_INLINE_FUNCTION
  void stencil_kernel_masked_uniform(const UniformView_t grid, const UniformIndices_t& indices, const ComponentIndex3D dir, real_u_t& phi_L, real_u_t& phi_R, real_u_t& f_L, real_u_t& f_C, real_u_t& f_R, const real_u_t mask, const bool is_periodic) const
  {
    const size_t ncells_1d = grid.extent(0);
    UniformIndices_t indices_L = indices;
    UniformIndices_t indices_R = indices;
    indices_L[dir] = (indices[dir] == 0) ? ncells_1d - 1 : indices[dir] - 1;
    indices_R[dir] = (indices[dir] == ncells_1d - 1) ? 0 : indices[dir] + 1;
    const real_u_t neighbor_mask_L = grid(indices_L[IX], indices_L[IY], indices_L[IZ], Mask);
    const real_u_t neighbor_mask_R = grid(indices_R[IX], indices_R[IY], indices_R[IZ], Mask);
    real_u_t a(1.), b(1.);
    if (!is_periodic && indices[dir] == 0)
    {
      constexpr bool nonPeriodicLeft = true;
      const auto coeff = nonuniform_stencil_coeff<nonPeriodicLeft>();
      f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
      if constexpr (zero_neighbors) return;
      phi_L = 0.;
      phi_R = grid(indices_R[IX], indices_R[IY], indices_R[IZ], Sol);  
    }     
    else if (!is_periodic && (indices[dir] == (ncells_1d - 1)))
    {
      constexpr bool nonPeriodicRight = false;
      const auto coeff = nonuniform_stencil_coeff<nonPeriodicRight>();
      f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
      if constexpr (zero_neighbors) return;
      phi_L = grid(indices_L[IX], indices_L[IY], indices_L[IZ], Sol);
      phi_R = 0.;  
    } 
    else
    {
      if (neighbor_mask_L <= 0.) 
      {
        a = mask / (mask - neighbor_mask_L);  
        if constexpr (!zero_neighbors)
          phi_L = 0.0;
      } //else if (neighbor_mask_L < 1) a = 1;  // First-order reconstruction 
      else 
      {
        a = 1.0;
        if constexpr (!zero_neighbors)
          phi_L = grid(indices_L[IX], indices_L[IY], indices_L[IZ], Sol);
      }
      if (neighbor_mask_R <= 0.) 
      {
        b = mask / (mask - neighbor_mask_R);
        if constexpr (!zero_neighbors)
          phi_R = 0.0;
      } //else if (neighbor_mask_R < 1) b = 1;  // First-order reconstruction 
      else 
      {
        b = 1.0;
        if constexpr (!zero_neighbors)
          phi_R = grid(indices_R[IX], indices_R[IY], indices_R[IZ], Sol);
      }
      const auto coeff = asymmetric_stencil_coeff(a, b);
      f_L = coeff[IX]; f_C = coeff[IY]; f_R = coeff[IZ];
    }
  }

  template <KernelMode kernel_mode, bool zero_neighbors = false>
  KOKKOS_INLINE_FUNCTION
  void stencil_kernel(const UniformView_t grid, const UniformIndices_t& indices, const size_t ncells_1d, const ComponentIndex3D dir, real_u_t& phi_L, real_u_t& phi_R, real_u_t& f_L, real_u_t& f_C, real_u_t& f_R, const bool is_periodic, const real_u_t mask) const
  {

    static_assert((kernel_mode == KernelMode::UNIFORM) | (kernel_mode == KernelMode::MASKED_UNIFORM), "Stencil kernel on uniform grid should be 'UNIFORM' or 'MASKED_UNIFORM'");

    if constexpr (kernel_mode == KernelMode::UNIFORM)
    { 
      stencil_kernel_uniform<zero_neighbors>(grid, indices, dir, phi_L, phi_R, f_L, f_C, f_R, is_periodic);
    }
    else if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
    {
      stencil_kernel_masked_uniform<zero_neighbors>(grid, indices, dir, phi_L, phi_R, f_L, f_C, f_R, mask, is_periodic);
    }
  }

  template <KernelMode kernel_mode>
  KOKKOS_INLINE_FUNCTION
  real_u_t operator_kernel(const UniformView_t grid, const UniformIndices_t& indices, const size_t ncells_1d, const Kokkos::Array<real_u_t, 3>& size, const Kokkos::Array<bool, 3>& periodic, const real_u_t mask = 0) const
  {
    real_u_t result(0.);
    const real_u_t phi_C = grid(indices[IX], indices[IY], indices[IZ], Sol);
    for ( ComponentIndex3D dir : {IX,IY,IZ} )
    {
      real_u_t phi_L(0.), phi_R(0.), f_L(0.), f_C(0.), f_R(0.);
      stencil_kernel<kernel_mode>(grid, indices, ncells_1d, dir, phi_L, phi_R, f_L, f_C, f_R, periodic[dir], mask);
      const real_u_t invh2 = 1.0 / (size[dir] * size[dir]);
      result += (f_L*phi_L + f_C*phi_C + f_R*phi_R) * invh2;
    }
    return result;
  }

  template <KernelMode kernel_mode, bool zero_neighbors = false>
  KOKKOS_INLINE_FUNCTION
  real_u_t update_kernel(const UniformView_t grid, const UniformIndices_t& indices, const size_t ncells_1d, const Kokkos::Array<real_u_t, 3>& size, const Kokkos::Array<bool, 3>& periodic, const real_u_t mask) const
  {
    real_u_t neighbors(0.), stencil_diag_coeff(0.);
    for ( ComponentIndex3D dir : {IX,IY,IZ} )
    {
      real_u_t phi_L(0.), phi_R(0.), f_L(0.), f_C(0.), f_R(0.);
      stencil_kernel<kernel_mode, zero_neighbors>(grid, indices, ncells_1d, dir, phi_L, phi_R, f_L, f_C, f_R, periodic[dir], mask);
      const real_u_t invh2 = 1.0 / (size[dir] * size[dir]);
      if constexpr (!zero_neighbors)
        neighbors += (f_L*phi_L + f_R*phi_R) * invh2;
      stencil_diag_coeff += f_C * invh2;
    }
    const real_u_t rhs = grid(indices[IX], indices[IY], indices[IZ], Rhs);
    if constexpr (zero_neighbors)
      return rhs / stencil_diag_coeff;
    else
      return (rhs - neighbors) / stencil_diag_coeff;
  }

  template <KernelMode kernel_mode, int initialiser = -1>
  KOKKOS_INLINE_FUNCTION
  void relax_kernel(UniformView_t grid, const UniformIndices_t& indices, const size_t ncells_1d, const Kokkos::Array<real_u_t, 3>& size, const Kokkos::Array<bool, 3>& periodic) const
  {
    constexpr real_u_t w_relax(1.25);

    real_u_t mask(0);
    if constexpr (KernelMode::MASKED_UNIFORM == kernel_mode)
    {
      mask = grid(indices[IX], indices[IY], indices[IZ], Mask);
      if (mask <= 0.) return;
    }
    
    real_u_t& solution = grid(indices[IX], indices[IY], indices[IZ], Sol);
    real_u_t solution_update(0), solution_diff(0);
    if constexpr (initialiser >= 0)
    {
      solution_update = update_kernel<kernel_mode, initialiser>(grid, indices, ncells_1d, size, periodic, mask);
      solution = w_relax * solution_update;
    }
    else 
    {
      solution_update = update_kernel<kernel_mode>(grid, indices, ncells_1d, size, periodic, mask);
      solution_diff = solution_update - solution;
      solution += w_relax * solution_diff;
    }
  }


  template <KernelMode kernel_mode, bool zero_initialise = false>
  void gauss_seidel(const level_t level)
  {
    constexpr bool is_red = true;
    constexpr bool is_black = false;
    gauss_seidel_colour<kernel_mode, zero_initialise, is_red>(level);
    gauss_seidel_colour<kernel_mode, zero_initialise, is_black>(level);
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
  {this->pdata = theory.pdata;};
  ~Multigrid() = default;
  // Multigrid 
  void solve(UserData& U_, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template <KernelMode kernel_mode> void V_cycle_uniform(UniformGrid& uniform_grid, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels, const int level_diff = 0);
  void V_cycle_amr(UniformGrid& uniform_grid, const int level, const int coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template<Target target, bool mask_filter> void Prolongation_correction(const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template<VarIndex var_index> real_t L2_norm(const level_t level, IterationSpace_levels& iterationspace_levels);
  real_t truncation_norm(const level_t level, IterationSpace_levels& iterationspace_levels);
  bool check_parents();
  bool check_neighbors();
  template <Target target, bool mask_filter> void prolongation_from_uniform_grid(UniformGrid& uniform_grids, IterationSpace_levels& iterationspace_levels);
  template <Target target, bool mask_filter, size_t N> void restrict_to_uniform_grid(UniformGrid& uniform_grids, IterationSpace_levels& iterationspace_levels, const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children);
  template <Target target, bool mask_filter, size_t N> void restrict_to_uniform_grid_scattered(UniformGrid& uniform_grids, IterationSpace_levels& iterationspace_levels, const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children);
  template <KernelMode kernel_mode, bool zero_initialise = false> void smoothing(const uint32_t nIterations, const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);                 
  template <KernelMode kernel_mode> void operator_stencil(const level_t level, IterationSpace_levels& iterationspace_levels);
  template <KernelMode kernel_mode> void residual(const level_t level, IterationSpace_levels& iterationspace_levels); 
  template <KernelMode kernel_mode, bool zero_initialise = false> void gauss_seidel(const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template <KernelMode kernel_mode, bool zero_initialise, bool is_red> void gauss_seidel_color(const level_t level, IterationSpace_levels& iterationspace_levels);
  template <KernelMode kernel_mode, int initialiser = -1, typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static void relax_kernel(Array1_t& U, const Array2_t& Ufulltree, const ForeachCell::CellIndex& iCell, const LightOctree& lmesh, const Kokkos::Array<real_t, 3>& size); 
  template <KernelMode kernel_mode, bool zero_neighbors = false, typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static real_t update_kernel(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const LightOctree& lmesh, const real_t mask = 0.);
  template <KernelMode kernel_mode, typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static real_t operator_kernel(const Array1_t& U, const Array2_t& Ufulltree, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const LightOctree& lmesh, const real_t mask = 0.); 
  template <KernelMode kernel_mode, bool zero_neighbors = false, typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static void stencil_kernel(const Array1_t& U, const Array2_t& Ufulltree, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R, const ForeachCell::CellIndex& iCell, const LightOctree& lmesh, const ComponentIndex3D dir, const real_t mask = 0.); 
  template <typename Array_t> KOKKOS_INLINE_FUNCTION static void stencil_kernel_uniform(const Array_t& Ufulltree, const CellIndex& iCell_L, const CellIndex& iCell_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R); 
  template <typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static void stencil_kernel_amr(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const CellIndex& iCell_L, const CellIndex& iCell_R, const CellIndex::Status& status_L, const CellIndex::Status& status_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R, const ComponentIndex3D dir); 
  template <bool zero_neighbors = false, typename Array_t> KOKKOS_INLINE_FUNCTION static void stencil_kernel_masked_uniform(const Array_t& Ufulltree, const real_t mask, const CellIndex& iCell_L, const CellIndex& iCell_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R); 


  void compute_mask(UniformGrid& uniform_grids, const int level_min, const int level_max, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  void prolongation_and_coarse_fine_transition(level_t level, IterationSpace_levels& iterationspace_levels, const VarIndex_MG Ifields_parents, const VarIndex_MG Ifields_children);

private:
  Theory_impl& m_theory;
  std::shared_ptr<Data> pdata;
  UserData::FieldAccessor_fulltree Usolution, Uresidual, Umask;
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
  ForeachCell::CellIndex iCell_c0 = iCell.getChildren(lmesh);
  int ns = foreach_sibling_scattered( ndim, iCell_c0, lmesh,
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
template <Target target, typename Array, typename Integer_t, size_t N>
void fill_fields(const ForeachCell& foreach_cell, Array& U, const level_t level, IterationSpace_levels& iterationspace_levels, const Kokkos::Array<Integer_t, N>& iFields, const Kokkos::Array<real_t, N>& values)
{
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool leaves_ghost = has_leaves_ghost<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool intermediates_ghost = has_intermediates_ghost<target>();

  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell("Fill fields", iter_space_level,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    for (size_t i(0ul); i < N; i++)
      U.at(iCell, iFields[i]) = values[i];
  });
}

template <Target target, int Index, typename Array>
void zero_initialise(const ForeachCell& foreach_cell, Array& U, const level_t level, IterationSpace_levels& iterationspace_levels)
{
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool leaves_ghost = has_leaves_ghost<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool intermediates_ghost = has_intermediates_ghost<target>();
  constexpr real_t zero = 0;

  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell("Zero initialise", iter_space_level,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    U.at(iCell, Index) = zero;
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
  const int8_t shift_x = 2u * (iCell.i() % 2u) - 1u;
  const int8_t shift_y = 2u * (iCell.j() % 2u) - 1u;
  const int8_t shift_z = 2u * (iCell.k() % 2u) - 1u;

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
    auto iCell_n_status = iCell.getNeighborStatus(offset_x, offset_y, offset_z, search_neighbor_intermediate);
    const auto Ifield_neighbour = (iCell_n_status == CellIndex::Status::BIGGER) ? Ifields_children : Ifields_parents;
    using StatusFilter_t = CellIndex::StatusFilter<CellIndex::Status::BIGGER, CellIndex::Status::SAME_SIZE, CellIndex::Status::LOCAL_TO_BLOCK>;
    const CellIndex iCell_n = iCell.getNeighbor<StatusFilter_t>( offset_x, offset_y, offset_z, search_neighbor_intermediate, iCell_n_status );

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
  const int8_t shift_x = 2u * (iCell.i() % 2u) - 1u;
  const int8_t shift_y = 2u * (iCell.j() % 2u) - 1u;
  const int8_t shift_z = 2u * (iCell.k() % 2u) - 1u;

  constexpr auto BIGGER_CELL = CellIndex::Status::INVALID;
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
    auto iCell_n_status = iCell.getNeighborStatus(offset_x, offset_y, offset_z, search_neighbor_intermediate);

    if constexpr (mask_filter)
    {
      DYABLO_ASSERT_KOKKOS_DEBUG(iCell_n_status != BIGGER_CELL, "Prolongation on mask_filtered levels cannot have bigger neighbors because it cannot be a leaf")
    }
    else
    {
      if (iCell_n_status == BIGGER_CELL) continue;
    }

    using StatusFilter_t = CellIndex::StatusFilter<CellIndex::Status::SAME_SIZE, CellIndex::Status::LOCAL_TO_BLOCK>;
    const CellIndex iCell_n = iCell.getNeighbor<StatusFilter_t>(offset_x, offset_y, offset_z, search_neighbor_intermediate, iCell_n_status );
    if constexpr (mask_filter)
    {
      const real_t mask = U.at(iCell_n, Imask);
      if (mask <= 0.) continue;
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

template <Target target, typename FieldAccessor >
void exchange_ghosts_at_level(FieldAccessor& Uexchange, const level_t level, const GhostCommPair& ghost_comm, Subset_levels& subset_levels, const MpiComm& mpi_comm)
{
  const bool is_single_MPI_process = (mpi_comm.MPI_Comm_size() == 1);
  if (is_single_MPI_process) return;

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
  // Pre-compute accessors for MPI ghost exchanges
  this->Usolution = U_.getAccessor_fulltree({{"solution",Isolution}});
  this->Uresidual = U_.getAccessor_fulltree({{"res",Iresidual}});
  this->Umask = U_.getAccessor_fulltree({{"mask",Imask}});
  // Create uniform grid
  const bool periodic_x = amr_mesh.getPeriodic(IX);
  const bool periodic_y = amr_mesh.getPeriodic(IY);
  const bool periodic_z = amr_mesh.getPeriodic(IZ);
  UniformGrid uniform_grid(level_coarse, pdata->U.getShape(), {periodic_x, periodic_y, periodic_z}, pdata->xmin, pdata->xmax, pdata->ymin, pdata->ymax, pdata->zmin, pdata->zmax);

  if (mpi_rank == 0) printf("Coarse Multigrid\n");
  real_t residual_value = std::numeric_limits<real_t>::max();
  residual<KernelMode::UNIFORM>(level_coarse, iterationspace_levels);
  residual_value = L2_norm<Iresidual>(level_coarse, iterationspace_levels);
  if (mpi_rank == 0) printf("Level %d Initial residual %.8e\n", level_coarse, residual_value);
  constexpr bool without_mask_filter = false; 
  
  // Truncation error
  operator_stencil<KernelMode::UNIFORM>(level_coarse, iterationspace_levels); // Operator stored in residual
  restrict_to_uniform_grid<Target::LOCALS, without_mask_filter>(uniform_grid, iterationspace_levels, kokkos_array<int>(Sol, Rhs), kokkos_array<int>(Isolution, Iresidual));
  uniform_grid.operator_stencil<KernelMode::UNIFORM>(uniform_grid.get_level_max());
  real_t truncation = uniform_grid.truncation_norm(uniform_grid.get_level_max());
  const real_t threshold = epsilon * truncation;
  do
  {   
    V_cycle_uniform<KernelMode::UNIFORM>(uniform_grid, iterationspace_levels, ghost_comms, subset_levels);
    residual<KernelMode::UNIFORM>(level_coarse, iterationspace_levels);
    residual_value = L2_norm<Iresidual>(level_coarse, iterationspace_levels);
    if (mpi_rank == 0) printf("Level %d, | Residual = %.8e | Threshold = %.8e |\n", level_coarse, residual_value, threshold);
  } while (residual_value > threshold);
  multigrid_utils::copy_fields<Target::ALL>(foreach_cell, pdata->Ufulltree, level_coarse, iterationspace_levels, kokkos_array<int>(Isolution), kokkos_array<int>(Ifield));
  
  if (mpi_rank == 0) printf("AMR Multigrid\n");
  for (level_t ilevel = level_coarse+1; ilevel <= level_max; ilevel++) 
  {
    const int coarsest_amr_level = - 1 + ilevel - pdata->mg_amr_level_range;
    compute_mask(uniform_grid, coarsest_amr_level, ilevel, iterationspace_levels, ghost_comms, subset_levels); // TODO: compute_mask should also filter the iOcts?

    multigrid_utils::injection_from_children<Target::LOCALS>(foreach_cell, pdata->Ufulltree, lmesh, ilevel, iterationspace_levels, kokkos_array<int>(Isolution), kokkos_array<int>(Iresidual));
    multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(this->Uresidual, ilevel, ghost_comms, subset_levels, mpi_comm);
    prolongation_and_coarse_fine_transition(ilevel, iterationspace_levels, Iresidual, Isolution);
    multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(this->Usolution, ilevel, ghost_comms, subset_levels, mpi_comm);
    // Truncation
    operator_stencil<KernelMode::AMR>(ilevel, iterationspace_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(this->Uresidual, ilevel, ghost_comms, subset_levels, mpi_comm);
    multigrid_utils::restriction_from_parents<Target::INTERMEDIATES_LOCAL, without_mask_filter>(foreach_cell, pdata->Ufulltree, ilevel - 1, iterationspace_levels, kokkos_array<int>(Isolution, Irhs), kokkos_array<int>(Isolution, Iresidual));
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(this->Usolution, ilevel - 1, ghost_comms, subset_levels, mpi_comm);
    operator_stencil<KernelMode::MASKED_UNIFORM>(ilevel - 1, iterationspace_levels);
    const real_t truncation = truncation_norm(ilevel - 1, iterationspace_levels);
    const real_t threshold = epsilon * truncation;
    
    do
    { 
      V_cycle_amr(uniform_grid, ilevel, coarsest_amr_level, iterationspace_levels, ghost_comms, subset_levels);
      residual<KernelMode::AMR>(ilevel, iterationspace_levels);
      residual_value = L2_norm<Iresidual>(ilevel, iterationspace_levels);
      if (mpi_rank == 0) printf("Level %d, | Residual = %.8e | Threshold = %.8e |\n", ilevel, residual_value, threshold);
    } while (residual_value > threshold);

    multigrid_utils::copy_fields<Target::ALL>(foreach_cell, pdata->Ufulltree, ilevel, iterationspace_levels, kokkos_array<int>(Isolution), kokkos_array<int>(Ifield));
  }
}


template<class Theory_impl> 
template<KernelMode kernel_mode>
void Multigrid<Theory_impl>::V_cycle_uniform(UniformGrid& uniform_grid, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels, const int level_diff)
{
  static_assert((kernel_mode == KernelMode::UNIFORM) | (kernel_mode == KernelMode::MASKED_UNIFORM), "KernelMode in V_cycle_uniform should be 'UNIFORM' or 'MASKED_UNIFORM'");

  ForeachCell& foreach_cell = pdata->foreach_cell; 
  const level_t level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  constexpr bool mask_filter = (kernel_mode == KernelMode::MASKED_UNIFORM);
  constexpr bool zero_initialise = mask_filter;
  constexpr Target target = (KernelMode::UNIFORM == kernel_mode) ? Target::LOCALS : Target::INTERMEDIATES_LOCAL;

  smoothing<kernel_mode, zero_initialise>(pdata->Npre, level_coarse, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<target>(this->Usolution, level_coarse, ghost_comms, subset_levels, mpi_comm);
  residual<kernel_mode>(level_coarse, iterationspace_levels);
  
  restrict_to_uniform_grid<target, mask_filter>(uniform_grid, iterationspace_levels, kokkos_array<int>(Rhs), kokkos_array<int>(Iresidual));
  uniform_grid.V_cycle<kernel_mode>(pdata->Npre, pdata->Npost, level_diff);
  prolongation_from_uniform_grid<target, mask_filter>(uniform_grid, iterationspace_levels);

  multigrid_utils::exchange_ghosts_at_level<target>(this->Usolution, level_coarse, ghost_comms, subset_levels, mpi_comm);
  smoothing<kernel_mode>(pdata->Npost, level_coarse, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<target>(this->Usolution, level_coarse, ghost_comms, subset_levels, mpi_comm);
}

template<class Theory_impl> 
void Multigrid<Theory_impl>::V_cycle_amr(UniformGrid& uniform_grid, const int level_max, const int coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels)
{
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const level_t level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  const level_t level_min = (level_coarse > coarsest_level) ? level_coarse : coarsest_level;
  constexpr bool with_mask_filter = true;
  constexpr bool without_mask_filter = false;
  constexpr bool zero_initialise = true;

  // Fine Pre-smoothing + restriction of residual
  smoothing<KernelMode::AMR>(pdata->Npre, level_max, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(this->Usolution, level_max, ghost_comms, subset_levels, mpi_comm);
  residual<KernelMode::AMR>(level_max, iterationspace_levels);
  multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(this->Uresidual, level_max, ghost_comms, subset_levels, mpi_comm);
  multigrid_utils::restriction_from_parents<Target::INTERMEDIATES_LOCAL, with_mask_filter>(foreach_cell, pdata->Ufulltree, level_max - 1, iterationspace_levels, kokkos_array<int>(Irhs), kokkos_array<int>(Iresidual));

  // Fine to coarse sweep
  for (level_t level = level_max - 1; level > level_min; level--)
  {
    smoothing<KernelMode::MASKED_UNIFORM, zero_initialise>(pdata->Npre, level, iterationspace_levels, ghost_comms, subset_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(this->Usolution, level, ghost_comms, subset_levels, mpi_comm);
    residual<KernelMode::MASKED_UNIFORM>(level, iterationspace_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(this->Uresidual, level, ghost_comms, subset_levels, mpi_comm);
    multigrid_utils::restriction_from_parents<Target::INTERMEDIATES_LOCAL, with_mask_filter>(foreach_cell, pdata->Ufulltree, level - 1, iterationspace_levels, kokkos_array<int>(Irhs), kokkos_array<int>(Iresidual));
  }

  // Coarse solve
  if (level_coarse > coarsest_level)
  {
    const level_t level_diff = level_coarse - coarsest_level;
    V_cycle_uniform<KernelMode::MASKED_UNIFORM>(uniform_grid, iterationspace_levels, ghost_comms, subset_levels, level_diff);
  }
  else
  {
    smoothing<KernelMode::MASKED_UNIFORM, zero_initialise>(pdata->Npre, level_min, iterationspace_levels, ghost_comms, subset_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(this->Usolution, level_min, ghost_comms, subset_levels, mpi_comm);
  }

  // Coarse to fine sweep
  for (level_t level = level_min + 1; level < level_max; level++)
  {
    Prolongation_correction<Target::INTERMEDIATES_LOCAL, with_mask_filter>(level, iterationspace_levels, ghost_comms, subset_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(this->Usolution, level, ghost_comms, subset_levels, mpi_comm);
    smoothing<KernelMode::MASKED_UNIFORM>(pdata->Npost, level, iterationspace_levels, ghost_comms, subset_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(this->Usolution, level, ghost_comms, subset_levels, mpi_comm);
  }

  // Fine correction + Post smoothing
  Prolongation_correction<Target::LOCALS, without_mask_filter>(level_max, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(this->Usolution, level_max, ghost_comms, subset_levels, mpi_comm);
  smoothing<KernelMode::AMR>(pdata->Npost, level_max, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(this->Usolution, level_max, ghost_comms, subset_levels, mpi_comm);
}


template<class Theory_impl> 
template<Target target, bool mask_filter> 
void Multigrid<Theory_impl>::Prolongation_correction(const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels)
{
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  
  multigrid_utils::injection_correction_from_children<target, mask_filter>(foreach_cell, pdata->Ufulltree, lmesh, level, iterationspace_levels, kokkos_array<int>(Isolution), kokkos_array<int>(Iresidual));
  multigrid_utils::exchange_ghosts_at_level<target>(this->Uresidual, level, ghost_comms, subset_levels, mpi_comm);
  multigrid_utils::prolongation_correction<target, mask_filter>(foreach_cell, pdata->Ufulltree, lmesh, level, iterationspace_levels, kokkos_array<int>(Iresidual), kokkos_array<int>(Isolution));
}


template<class Theory_impl> 
template< Target target, bool mask_filter, size_t N >
void Multigrid<Theory_impl>::restrict_to_uniform_grid_scattered(
  UniformGrid& uniform_grids, 
  IterationSpace_levels& iterationspace_levels,
  const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children) 
{ // TODO: Add Target?
  const auto& U = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  const level_t level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  const level_t level_grid_max = uniform_grids.get_level_max();
  auto grid = uniform_grids.at_level(level_grid_max);
  const size_t ncells_1d = grid.extent(0);

  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool without_leaves_ghost = false;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_intermediates_ghost = false;

  // TODO: Iterate over parents? If so, take care of not counting ghosts
  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level_coarse, U.getShape());
  // Count number of cells to send
  // TODO: Better selection for masked data. SHould already be ni the iterationspace
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm(); 
  const int mpi_size = mpi_comm.MPI_Comm_size();
  const int mpi_rank = mpi_comm.MPI_Comm_rank();
  const bool has_MPI = mpi_size > 1;
  const uint32_t b = iter_space_level.bx() / 2;
  const uint32_t nbCellsPerBlock = b*b*b;
  const int size_to_send = iter_space_level.iOct_count() * nbCellsPerBlock;
  std::vector<int> cells_sizes( mpi_size ), cells_data_sizes( mpi_size ), cells_sizes_begin( mpi_size ), cells_data_sizes_begin( mpi_size );
  if (has_MPI)
    mpi_comm.MPI_Allgather(&size_to_send, cells_sizes.data(), 1);
  else
    cells_sizes[0] = size_to_send;
  const uint32_t recv_sizes = std::accumulate(cells_sizes.begin(), cells_sizes.end(), 0);
  for (int i = 0; i < mpi_size; i++)
    cells_data_sizes[i] = cells_sizes[i]*N;
  std::exclusive_scan(cells_sizes.begin(), cells_sizes.end(), cells_sizes_begin.begin(), 0);
  std::exclusive_scan(cells_data_sizes.begin(), cells_data_sizes.end(), cells_data_sizes_begin.begin(), 0);
  const uint32_t offset_index = cells_sizes_begin[mpi_rank];
  const uint32_t offset_data = cells_data_sizes_begin[mpi_rank];

  auto tmp_cells = uniform_grids.get_tmp_cells<N>(recv_sizes);
  auto tmp_indices = uniform_grids.get_tmp_indices(recv_sizes);

  Kokkos::parallel_for("Restriction", size_to_send, 
    KOKKOS_LAMBDA( const uint32_t index)
  {
    constexpr real_u_t inv_eight = 0.125; 
    const ForeachCell::SearchMode_local search_local(ForeachCell::SearchMode_local::ASSERT);

    uint32_t iOct = index/nbCellsPerBlock;
    uint32_t idx = index%nbCellsPerBlock;
    uint32_t k = idx/(b*b);
    uint32_t j = (idx - k*b*b)/b;
    uint32_t i = idx - j*b - k*b*b;
    uint32_t idx_c = 2*(i + 2*b*(j + 2*k*b));
    CellIndex iCell = iter_space_level.getCellIndex(iOct, idx_c, 2*i, 2*j, 2*k);

    Kokkos::Array<real_u_t,N> tmp;
    for (size_t n(0); n < N; n++)
      tmp[n] = 0;

    for (int16_t dz = 0; dz < 2; dz++)
    for (int16_t dy = 0; dy < 2; dy++)
    for (int16_t dx = 0; dx < 2; dx++)
    {
      using StatusFilter_t = CellIndex::StatusFilter<CellIndex::Status::SAME_SIZE, CellIndex::Status::LOCAL_TO_BLOCK>;
      CellIndex iCell_n = iCell.getNeighbor<StatusFilter_t>(dx,dy,dz, search_local);
      real_t mask = U.at(iCell_n, Imask);
      if constexpr (mask_filter)
      if (mask < 0) continue;
      
      for (size_t n(0); n < N; n++)
        tmp[n] += U.at(iCell_n, iFields_children[n]);
    }
    for (size_t n(0); n < N; n++)
      tmp_cells(offset_data + N*index + n) = tmp[n]*inv_eight;

    auto lc = lmesh.get_logical_coords(iCell.iOct());
    tmp_indices(offset_index + index) = b*lc[IX] + i + ncells_1d*(b*lc[IY] + j) + ncells_1d*ncells_1d*(b*lc[IZ] + k);
  });

  if (has_MPI)
  {
    #ifdef MPI_IS_CUDA_AWARE 
      Kokkos::fence();
      mpi_comm.MPI_Allgatherv_inplace(tmp_indices.data(), cells_sizes.data());
      mpi_comm.MPI_Allgatherv_inplace(tmp_cells.data(), cells_data_sizes.data());
      Kokkos::fence();
    #else
      auto tmp_indices_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tmp_indices);
      mpi_comm.MPI_Allgatherv_inplace(tmp_indices_host.data(), cells_sizes.data());
      Kokkos::deep_copy(tmp_indices, tmp_indices_host);
      auto tmp_cells_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tmp_cells);
      mpi_comm.MPI_Allgatherv_inplace(tmp_cells_host.data(), cells_data_sizes.data());
      Kokkos::deep_copy(tmp_cells, tmp_cells_host);
    #endif
  }

  Kokkos::parallel_for("Copy back to grid", recv_sizes*N,
    KOKKOS_LAMBDA (const size_t index)
  {
    const size_t indice = index/N;
    const size_t n = index % N;
    const size_t idx = tmp_indices(indice);
    const size_t k = idx / (ncells_1d*ncells_1d);
    const size_t j = (idx - k*ncells_1d*ncells_1d) / ncells_1d;
    const size_t i = idx - k*ncells_1d*ncells_1d - j*ncells_1d; 
    grid(i, j, k, iFields_parents[n]) = tmp_cells(index);
  });
}

template<class Theory_impl> 
template< Target target, bool mask_filter, size_t N >
void Multigrid<Theory_impl>::restrict_to_uniform_grid_scattered(
  UniformGrid& uniform_grids, 
  IterationSpace_levels& iterationspace_levels,
  const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children) 
{ // TODO: Add Target?
  const auto& U = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  const level_t level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  const level_t level_grid_max = uniform_grids.get_level_max();
  auto grid = uniform_grids.at_level(level_grid_max);
  const size_t ncells_1d = grid.extent(0);

  constexpr bool leaves_local = !mask_filter;
  constexpr bool without_leaves_ghost = false;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_intermediates_ghost = false;

  // TODO: Iterate over parents? If so, take care of not counting ghosts
  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level_coarse, U.getShape());
  // Count number of cells to send
  // TODO: Better selection for masked data. SHould already be ni the iterationspace
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm(); 
  auto mpi_size = mpi_comm.MPI_Comm_size();
  auto mpi_rank = mpi_comm.MPI_Comm_rank();
  const bool has_MPI = mpi_size > 1;
  const uint32_t b = iter_space_level.bx() / 2;
  const uint32_t nbCellsPerBlock = b*b*b;
  const int size_to_send = iter_space_level.iOct_count() * nbCellsPerBlock;
  std::vector<int> cells_sizes( mpi_size ), cells_sizes_begin( mpi_size );
  if (has_MPI)
    mpi_comm.MPI_Allgather(&size_to_send, cells_sizes.data(), 1);
  else
    cells_sizes[0] = size_to_send;
  const uint32_t recv_sizes = std::accumulate(cells_sizes.begin(), cells_sizes.end(), 0);
  std::exclusive_scan(cells_sizes.begin(), cells_sizes.end(), cells_sizes_begin.begin(), 0);
  const uint32_t index_offset = cells_sizes_begin[mpi_rank];

  auto tmp_cells = uniform_grids.get_tmp_cells<N>(recv_sizes);
  auto tmp_indices = uniform_grids.get_tmp_indices(recv_sizes);

  Kokkos::parallel_for("Restriction", size_to_send, 
    KOKKOS_LAMBDA( const uint32_t index)
  {
    constexpr real_u_t inv_eight = 0.125; 
    const ForeachCell::SearchMode_local search_local(ForeachCell::SearchMode_local::ASSERT);

    uint32_t iOct = index/nbCellsPerBlock;
    uint32_t idx = index%nbCellsPerBlock;
    uint32_t k = idx/(b*b);
    uint32_t j = (idx - k*b*b)/b;
    uint32_t i = idx - j*b - k*b*b;
    CellIndex iCell = iter_space_level.getCellIndex(iOct, 2*i, 2*j, 2*k);

    Kokkos::Array<real_u_t,N> tmp;
    for (size_t n(0); n < N; n++)
      tmp[n] = 0;

    for (int16_t dz = 0; dz < 2; dz++)
    for (int16_t dy = 0; dy < 2; dy++)
    for (int16_t dx = 0; dx < 2; dx++)
    {
      CellIndex iCell_n = iCell.getNeighbor({dx,dy,dz}, search_local);
      for (size_t n(0); n < N; n++)
        tmp[n] += U.at(iCell_n, iFields_children[n]);
    }
    for (size_t n(0); n < N; n++)
      tmp_cells(index_offset + index + recv_sizes*n) = tmp[n]*inv_eight;

    auto lc = lmesh.get_logical_coords(iCell.iOct);
    tmp_indices(index_offset + index) = b*lc[IX] + i + ncells_1d*(b*lc[IY] + j) + ncells_1d*ncells_1d*(b*lc[IZ] + k);
  });

  // First_mpi_level reduction, common to all tasks
  if (has_MPI)
  {
    #ifdef MPI_IS_CUDA_AWARE 
      Kokkos::fence();
      mpi_comm.MPI_Allgatherv_inplace(tmp_indices.data(), cells_sizes.data());
      for (uint32_t i(0); i < N; i++)
        mpi_comm.MPI_Allgatherv_inplace(tmp_cells.data() + i*recv_sizes, cells_sizes.data());
      Kokkos::fence();
    #else
      auto tmp_indices_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tmp_indices);
      mpi_comm.MPI_Allgatherv_inplace(tmp_indices_host.data(), cells_sizes.data());
      Kokkos::deep_copy(tmp_indices, tmp_indices_host);
      auto tmp_cells_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tmp_cells);
      for (uint32_t i(0); i < N; i++)
        mpi_comm.MPI_Allgatherv_inplace(tmp_cells_host.data() + i*recv_sizes, cells_sizes.data());
      Kokkos::deep_copy(tmp_cells, tmp_cells_host);
    #endif
  }

  Kokkos::parallel_for("Copy back to grid", recv_sizes*N,
    KOKKOS_LAMBDA (const size_t index)
  {
    const size_t indice = index/N;
    const size_t n = index % N;
    const size_t idx = tmp_indices(indice);
    const size_t k = idx / (ncells_1d*ncells_1d);
    const size_t j = (idx - k*ncells_1d*ncells_1d) / ncells_1d;
    const size_t i = idx - k*ncells_1d*ncells_1d - j*ncells_1d; 
    grid(i, j, k, iFields_parents[n]) = tmp_cells(indice + recv_sizes*n);
  });
}

template<bool mask_filter, typename Array_t>
KOKKOS_INLINE_FUNCTION
void prolongation_from_uniform_grid_kernel(const UniformGrid& uniform_grids, const UniformView_t grid, 
  Array_t& U, const CellIndex& iCell, const real_t ncells_1d,
  const Kokkos::Array<real_t, 3>& size, const ForeachCell::CellMetaData& cells,
  const Kokkos::Array<bool, 3>& periodic)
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
  const auto result = uniform_grids.prolongation_kernel<mask_filter>(grid, cell_lc, ncells_1d, periodic);
  U.at( iCell, Isolution ) += result;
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
  const Kokkos::Array<bool, 3> periodic = uniform_grids.getPeriodic();

  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level_coarse, U.getShape());
  foreach_cell.foreach_cell( "Prolong to coarse cells", iter_space_level,
    KOKKOS_LAMBDA( const CellIndex& iCell)
  {
    prolongation_from_uniform_grid_kernel<mask_filter>(uniform_grids, grid, U, iCell, ncells_1d, size, cells, periodic);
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

  const bool has_MPI = mpi_comm.MPI_Comm_size() > 1;
  if (has_MPI)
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
  const bool has_MPI = mpi_comm.MPI_Comm_size() > 1;
  if (has_MPI)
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
    const auto level = lmesh.getLevel(iCell.iOct());
    if (level == level_coarse) return; // Coarsest level has no parent
    const auto lc = lmesh.get_logical_coords(iCell.iOct());
    const auto iCell_p = iCell.getParent(lmesh);
    const auto lcp = lmesh.get_logical_coords(iCell_p.iOct());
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
    for (int ix(-1); ix <= 1; ++ix)
    for (int iy(-1); iy <= 1; ++iy)
    for (int iz(-1); iz <= 1; ++iz)
    {
      [[maybe_unused]] CellIndex iCell_n = iCell.getNeighbor(ix, iy, iz, search_neighbor);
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
 * @param level_min        The minimum grid level on which to compute the mask.
 * @param level_max        The maximum grid level on which to compute the mask.
 * @param ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::compute_mask(UniformGrid& uniform_grids, const int level_min, const int level_max, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels)
{
  auto U = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  auto& amr_mesh = foreach_cell.get_amr_mesh();
  const level_t level_coarse = amr_mesh.get_level_min();
  const level_t level_min_amrgrid = (level_min < level_coarse) ? level_coarse : level_min;
  const MpiComm& mpi_comm = amr_mesh.getMpiComm();
  const auto ntasks_per_level = uniform_grids.ntasks_per_level;
  const int level_grid_max = uniform_grids.get_level_max();
  constexpr bool without_mask_filter = false; // No mask yet. 

  // Initialise mask for leaves to -1
  constexpr bool with_leaves_local = true;
  constexpr bool with_leaves_ghost = true;
  constexpr bool without_intermediates_local = false;
  constexpr bool without_intermediates_ghost = false;
  ForeachCell::IterationSpace_fullArray_impl<with_leaves_local, with_leaves_ghost, without_intermediates_local, without_intermediates_ghost> iter_space_leaves(pdata->U.getShape());
  foreach_cell.foreach_cell("Mask negative fill", iter_space_leaves, 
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
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(this->Umask, level, ghost_comms, subset_levels, mpi_comm);
  }

  // Compute mask on uniform grids
  if (level_min < level_coarse)
  {
    const level_t level_diff = level_coarse - level_min;
    if (ntasks_per_level[level_grid_max] == 1)
      restrict_to_uniform_grid<Target::INTERMEDIATES_LOCAL, without_mask_filter>(uniform_grids, iterationspace_levels, kokkos_array<int>(Mask), kokkos_array<int>(Imask));
    else
      restrict_to_uniform_grid_scattered<Target::INTERMEDIATES_LOCAL, without_mask_filter>(uniform_grids, iterationspace_levels, kokkos_array<int>(Mask), kokkos_array<int>(Imask));
    for (level_t ilevel_diff = 1; ilevel_diff < level_diff; ilevel_diff++)
    {
      uniform_grids.restriction<without_mask_filter, Mask, Mask>(level_grid_max - ilevel_diff);
      if (ntasks_per_level[level_grid_max] == ntasks_per_level[level_grid_max])
        uniform_grids.gather<Mask>(level_grid_max);
    }
  }
}

template<class Theory_impl>
void Multigrid<Theory_impl>::prolongation_and_coarse_fine_transition(level_t level, IterationSpace_levels& iterationspace_levels, const VarIndex_MG Ifields_parents, const VarIndex_MG Ifields_children)
{
  auto& U = pdata->U;
  auto& Ufulltree = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  constexpr bool with_leaves_local = true;
  constexpr bool without_intermediates_local = false;
  constexpr bool without_leaves_ghost = false;
  constexpr bool without_intermediates_ghost = false;

  const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, without_intermediates_local, without_intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell( "Prolongation and coarse-fine", iter_space_level,
    KOKKOS_LAMBDA( const CellIndex& iCell )
  {
    ForeachCell::SearchMode_intermediates search_neighbor_intermediate(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::GETLEAF);

    const int shift_x = (iCell.i() & 1u) ? 1 : -1;
    const int shift_y = (iCell.j() & 1u) ? 1 : -1;
    const int shift_z = (iCell.k() & 1u) ? 1 : -1;

    Kokkos::Array<real_t, 8> neighbour_values;
    // Get neighbour values
    bool bigger_x(false), bigger_y(false), bigger_z(false);
    for (int dz(0); dz <= 1; dz++)
    for (int dy(0); dy <= 1; dy++)
    for (int dx(0); dx <= 1; dx++)
    {
      const int idx = dx + 2 * (dy + 2* dz);
      const int offset_x = dx*shift_x;
      const int offset_y = dy*shift_y;
      const int offset_z = dz*shift_z;
      auto iCell_n_status = iCell.getNeighborStatus( offset_x, offset_y, offset_z, search_neighbor_intermediate);
      bool is_bigger = (iCell_n_status == CellIndex::Status::BIGGER);
      auto Ifield_neighbour = is_bigger ? Ifields_children : Ifields_parents;
      using StatusFilter_t = CellIndex::StatusFilter<CellIndex::Status::BIGGER, CellIndex::Status::SAME_SIZE, CellIndex::Status::LOCAL_TO_BLOCK>;
      const CellIndex iCell_n = iCell.getNeighbor<StatusFilter_t>(offset_x, offset_y, offset_z, search_neighbor_intermediate, iCell_n_status);
      neighbour_values[idx] = Ufulltree.at( iCell_n, Ifield_neighbour );
      if (idx == 1)
        bigger_x = is_bigger;
      else if (idx == 2)
        bigger_y = is_bigger;
      else if (idx == 4)
        bigger_z = is_bigger;
    }

    // Store prolongation result
    constexpr real_t f000 = 27./64;
    constexpr real_t f001 = 9./64.;
    constexpr real_t f011 = 3./64.;
    constexpr real_t f111 = 1./64.;
    U.at(iCell, Ifields_children) += f000*neighbour_values[0]
                                    +f001*(neighbour_values[1] + neighbour_values[2] + neighbour_values[4]) 
                                    +f011*(neighbour_values[3] + neighbour_values[5] + neighbour_values[6])
                                    +f111*neighbour_values[7] ;

    // Store coarse-fine interface
    constexpr real_t f1 = 9./32;
    constexpr real_t f2 = 3./32;
    constexpr real_t f3 = 1./32;
    if (bigger_x)
    {

      U.at(iCell, Iphix) = f1*(neighbour_values[0] + neighbour_values[1])
              + f2*(neighbour_values[2] + neighbour_values[3] + neighbour_values[4] + neighbour_values[5])
              + f3*(neighbour_values[6] + neighbour_values[7]);
    }

    if (bigger_y)
    {
      U.at(iCell, Iphiy) = f1*(neighbour_values[0] + neighbour_values[2])
              + f2*(neighbour_values[1] + neighbour_values[3] + neighbour_values[4] + neighbour_values[6])
              + f3*(neighbour_values[5] + neighbour_values[7]);
    }

    if (bigger_z)
    {
      U.at(iCell, Iphiz) = f1*(neighbour_values[0] + neighbour_values[4])
              + f2*(neighbour_values[1] + neighbour_values[2] + neighbour_values[5] + neighbour_values[6])
              + f3*(neighbour_values[3] + neighbour_values[7]);
    }
  });
  multigrid_utils::prolongation<Target::INTERMEDIATES_LOCAL>(foreach_cell, pdata->Ufulltree, lmesh, level, iterationspace_levels, kokkos_array<int>(Ifields_parents), kokkos_array<int>(Ifields_children));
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
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM>(U, Ufulltree, iCell, size, lmesh);
      Ufulltree.at(iCell, Iresidual) = Ufulltree.at(iCell, Irhs) - operator_value;
    });
  }
  else if constexpr (kernel_mode == KernelMode::AMR)
  {
    const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, without_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Residual", iter_space_level,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<KernelMode::AMR>(U, Ufulltree, iCell, size, lmesh);
      U.at(iCell, Iresidual) = U.at(iCell, Irhs) - operator_value;
    });
    const auto iter_space_level_inter = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Residual", iter_space_level_inter,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM>(U, Ufulltree, iCell, size, lmesh);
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
      const real_t operator_value = operator_kernel<KernelMode::MASKED_UNIFORM>(U, Ufulltree, iCell, size, lmesh, mask);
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
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM>(U, Ufulltree, iCell, size, lmesh);
      Ufulltree.at(iCell, Iresidual) = operator_value;
    });
  }
  else if constexpr (kernel_mode == KernelMode::AMR)
  {
    const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, without_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Operator", iter_space_level,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<KernelMode::AMR>(U, Ufulltree, iCell, size, lmesh);
      U.at(iCell, Iresidual) = operator_value;
    });
    const auto iter_space_level_inter = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Operator", iter_space_level_inter,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM>(U, Ufulltree, iCell, size, lmesh);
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
      const real_t operator_value = operator_kernel<KernelMode::MASKED_UNIFORM>(U, Ufulltree, iCell, size, lmesh, mask);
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
  * @param[in] mask Cell mask (used for intermediate correction).
  * @return Computed Laplacian value.
  */
template<class Theory_impl>
template <KernelMode kernel_mode, typename Array1_t, typename Array2_t>
KOKKOS_INLINE_FUNCTION
real_t Multigrid<Theory_impl>::operator_kernel(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const LightOctree& lmesh, const real_t mask) 
{
  real_t result(0.);
  const real_t phi_C = Ufulltree.at(iCell, Isolution);
  for ( ComponentIndex3D dir : {IX,IY,IZ} )
  {
    real_t phi_L(0.), phi_R(0.), f_L(0.), f_C(0.), f_R(0.);
    stencil_kernel<kernel_mode>(U, Ufulltree, phi_L, phi_R, f_L, f_C, f_R, iCell, lmesh, dir, mask);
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
  * @param[in] nIterations Number of smoothing iterations.
  * @param[in] level Multigrid level
  * @param[in] ghost_comm_minimal Minimal ghost communicator for data exchange.
  */
template<class Theory_impl>
template <KernelMode kernel_mode, bool zero_initialise>
void Multigrid<Theory_impl>::smoothing(const uint32_t nIterations, const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comm, Subset_levels& subset_levels) 
{
  if constexpr (kernel_mode >= KernelMode::COUNT)
    static_assert(kernel_mode < KernelMode::COUNT, "Kernel mode support");  
  
  const MpiComm& mpi_comm = pdata->foreach_cell.get_amr_mesh().getMpiComm();
  constexpr Target target = (KernelMode::MASKED_UNIFORM == kernel_mode) ? Target::INTERMEDIATES_LOCAL : Target::LOCALS;
  for (uint32_t i(0u); i < nIterations; i++) 
  {
    if (zero_initialise && i == 0)
      gauss_seidel<kernel_mode, true>(level, iterationspace_levels, ghost_comm, subset_levels);
    else
      gauss_seidel<kernel_mode>(level, iterationspace_levels, ghost_comm, subset_levels);
    if (i < nIterations - 1u) multigrid_utils::exchange_ghosts_at_level<target>(this->Usolution, level, ghost_comm, subset_levels, mpi_comm);
  }
}
/**
  * @brief Execute one red-black Gauss–Seidel iteration at a given level.
  *
  * Performs one complete Gauss–Seidel sweep, alternating between red and black cells.
  *
  * @tparam kernel_mode Kernel mode controlling the relaxation scheme.
  * @param[in] level Multigrid level.
  * @param[in] ghost_comm_minimal Ghost communicator for MPI data exchange.
  */
template<class Theory_impl>
template< KernelMode kernel_mode, bool zero_initialise > 
void Multigrid<Theory_impl>::gauss_seidel(const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comm, Subset_levels& subset_levels)
{

  const MpiComm& mpi_comm = pdata->foreach_cell.get_amr_mesh().getMpiComm();
  constexpr Target target = (KernelMode::MASKED_UNIFORM == kernel_mode) ? Target::INTERMEDIATES_LOCAL : Target::LOCALS;
  constexpr bool is_red = true;
  constexpr bool is_black = false;
  gauss_seidel_color<kernel_mode, zero_initialise, is_red>(level, iterationspace_levels);
  multigrid_utils::exchange_ghosts_at_level<target>(this->Usolution, level, ghost_comm, subset_levels, mpi_comm);
  gauss_seidel_color<kernel_mode, zero_initialise, is_black>(level, iterationspace_levels); 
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
  CellIndex getCellIndex(uint32_t iOct_in, uint32_t index, uint32_t i, uint32_t j, uint32_t k) const
  {
    const int offset = (((j + k)%2) != is_red); 
    const int b = 2*bx();
    i = 2 * i + offset;
    index = i + b * (j + k*by());
    CellIndex res = Base::getCellIndex(iOct_in, index, i, j, k, b, by(), bz());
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
template< KernelMode kernel_mode, bool zero_initialise, bool is_red >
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
      relax_kernel<KernelMode::UNIFORM>(U, Ufulltree, iCell, lmesh, size);
    });
  }
  else if constexpr (KernelMode::AMR == kernel_mode)
  {
    IterationSpace_gauss_seidel_level<is_red, with_leaves, without_intermediates> gs_space_level_leaves(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell("Gauss-Seidel", gs_space_level_leaves,
      KOKKOS_LAMBDA(const CellIndex& iCell)
    {
      relax_kernel<KernelMode::AMR>(U, Ufulltree, iCell, lmesh, size);
    });
    IterationSpace_gauss_seidel_level<is_red, without_leaves, with_intermediates> gs_space_level_intermediates(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell("Gauss-Seidel", gs_space_level_intermediates,
      KOKKOS_LAMBDA(const CellIndex& iCell)
    {
      relax_kernel<KernelMode::UNIFORM>(U, Ufulltree, iCell, lmesh, size);
    });
  }
  else if constexpr (KernelMode::MASKED_UNIFORM == kernel_mode)
  {
    constexpr int initialiser = (zero_initialise && is_red) ? 1
                              : (zero_initialise && !is_red) ? 0
                              : -1;
    IterationSpace_gauss_seidel_level<is_red, without_leaves, with_intermediates> gs_space_level(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell("Gauss-Seidel", gs_space_level,
      KOKKOS_LAMBDA(const CellIndex& iCell)
    {
      relax_kernel<kernel_mode, initialiser>(U, Ufulltree, iCell, lmesh, size);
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
  */
template<class Theory_impl>
template< KernelMode kernel_mode, int initialiser, typename Array1_t, typename Array2_t > 
KOKKOS_INLINE_FUNCTION
void Multigrid<Theory_impl>::relax_kernel(Array1_t& U, const Array2_t& Ufulltree, const ForeachCell::CellIndex& iCell, const LightOctree& lmesh, const Kokkos::Array<real_t, 3>& size) 
{
  constexpr real_t w_relax(1.25);
  real_t mask(0.);
  if constexpr (KernelMode::MASKED_UNIFORM == kernel_mode)
  {
    mask = Ufulltree.at(iCell, Imask);
    if (mask <= 0.) return;
  }

  real_t& solution = Ufulltree.at(iCell, Isolution);
  real_t solution_update(0), solution_diff(0);
  if constexpr (initialiser >= 0)
  {
    solution_update = update_kernel<kernel_mode, initialiser>(U, Ufulltree, iCell, size, lmesh, mask);
    solution = w_relax * solution_update;
  }
  else 
  {
    solution_update = update_kernel<kernel_mode>(U, Ufulltree, iCell, size, lmesh, mask);
    solution_diff = solution_update - solution;
    solution += w_relax * solution_diff;
  }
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

  * @param[in] mask Mask value.
  * @return Updated solution value for the cell.
  */
template<class Theory_impl>
template <KernelMode kernel_mode, bool zero_neighbors, typename Array1_t, typename Array2_t>
KOKKOS_INLINE_FUNCTION
real_t Multigrid<Theory_impl>::update_kernel(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const LightOctree& lmesh, const real_t mask) 
{
  real_t neighbors(0.), stencil_diag_coeff(0.);
  for ( ComponentIndex3D dir : {IX,IY,IZ} )
  {
    real_t phi_L(0.), phi_R(0.), f_L(0.), f_C(0.), f_R(0.);
    stencil_kernel<kernel_mode, zero_neighbors>(U, Ufulltree, phi_L, phi_R, f_L, f_C, f_R, iCell, lmesh, dir, mask);
    const real_t invh2 = 1.0 / (size[dir] * size[dir]);
    if constexpr (!zero_neighbors)
      neighbors += (f_L*phi_L + f_R*phi_R) * invh2;
    stencil_diag_coeff += f_C * invh2;
  }
  const real_t rhs = Ufulltree.at(iCell, Irhs);
  if constexpr (zero_neighbors)
    return rhs / stencil_diag_coeff;
  else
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
  * @param[in] dir Direction of the stencil.
  * @param[in] mask Mask value (used in correction mode).
  */
template<class Theory_impl>
template <KernelMode kernel_mode, bool zero_neighbors, typename Array1_t, typename Array2_t>
KOKKOS_INLINE_FUNCTION
void Multigrid<Theory_impl>::stencil_kernel(const Array1_t& U, const Array2_t& Ufulltree, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R, const CellIndex& iCell, const LightOctree& lmesh, const ComponentIndex3D dir, const real_t mask) 
{
  constexpr auto BIGGER_CELL = CellIndex::Status::INVALID;
  ForeachCell::SearchMode_intermediates search_neighbor(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::INVALID);
  const auto iCell_L_status = iCell.getNeighborStatus(-(dir==IX), -(dir==IY), -(dir==IZ), search_neighbor);
  const auto iCell_R_status = iCell.getNeighborStatus((dir==IX), (dir==IY), (dir==IZ), search_neighbor);
  DYABLO_ASSERT_KOKKOS_DEBUG( CellIndex::level_diff(iCell_L_status) >= 0, "Cannot have smaller neighbor" );
  DYABLO_ASSERT_KOKKOS_DEBUG( CellIndex::level_diff(iCell_R_status) >= 0, "Cannot have smaller neighbor" );
  const bool compute_L = (BIGGER_CELL != iCell_L_status && !CellIndex::is_boundary(iCell_L_status));
  const bool compute_R = (BIGGER_CELL != iCell_R_status && !CellIndex::is_boundary(iCell_R_status));
  CellIndex iCell_L, iCell_R;
  
  using StatusFilter_t = CellIndex::StatusFilter<CellIndex::Status::SAME_SIZE, CellIndex::Status::LOCAL_TO_BLOCK>;
  if (compute_L)
    iCell_L = iCell.getNeighbor<StatusFilter_t>(-(dir==IX), -(dir==IY), -(dir==IZ), search_neighbor, iCell_L_status);
  if (compute_R)
    iCell_R = iCell.getNeighbor<StatusFilter_t>((dir==IX), (dir==IY), (dir==IZ), search_neighbor, iCell_R_status);

  if (CellIndex::is_boundary(iCell_L_status))
  {
    constexpr bool nonPeriodicLeft = true;
    const auto coeff = Theory_impl::template nonuniform_stencil_coeff<nonPeriodicLeft>();
    f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
    if constexpr (zero_neighbors) return;
    phi_L = 0.;
    phi_R = U.at(iCell_R, Isolution); 
  }
  else if (CellIndex::is_boundary(iCell_R_status))
  {
    constexpr bool nonPeriodicRight = false;
    const auto coeff = Theory_impl::template nonuniform_stencil_coeff<nonPeriodicRight>();
    f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
    if constexpr (zero_neighbors) return;
    phi_L = U.at(iCell_L, Isolution);
    phi_R = 0.;
  }
  else
  {
    if constexpr (kernel_mode == KernelMode::UNIFORM)
    { 
      stencil_kernel_uniform(Ufulltree, iCell_L, iCell_R, phi_L, phi_R, f_L, f_C, f_R);
    }
    if constexpr (kernel_mode == KernelMode::AMR)
    {
      stencil_kernel_amr(U, Ufulltree, iCell, iCell_L, iCell_R, iCell_L_status, iCell_R_status, phi_L, phi_R, f_L, f_C, f_R, dir);
    }
    else if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
    {
      stencil_kernel_masked_uniform<zero_neighbors>(Ufulltree, mask, iCell_L, iCell_R, phi_L, phi_R, f_L, f_C, f_R);
    }
  }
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
void Multigrid<Theory_impl>::stencil_kernel_amr(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const CellIndex& iCell_L, const CellIndex& iCell_R, const CellIndex::Status& status_L, const CellIndex::Status& status_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R, const ComponentIndex3D dir) 
{
  constexpr auto BIGGER_CELL = CellIndex::Status::INVALID;
  constexpr bool CoarserOnLeft = true;
  constexpr bool CoarserOnRight = false;
  constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};
  if (BIGGER_CELL == status_L)
  {
    const auto coeff = Theory_impl::template nonuniform_stencil_coeff<CoarserOnLeft>();
    f_L = coeff[IX]; f_C = coeff[IY]; f_R = coeff[IZ];
    phi_L = U.at(iCell, IP[dir]);
    phi_R = Ufulltree.at(iCell_R, Isolution);
  }
  else if (BIGGER_CELL == status_R)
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
template <bool zero_neighbors, typename Array_t>
KOKKOS_INLINE_FUNCTION
void Multigrid<Theory_impl>::stencil_kernel_masked_uniform(const Array_t& Ufulltree, const real_t mask, const CellIndex& iCell_L, const CellIndex& iCell_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R) 
{
  constexpr bool CoarserOnLeft = true;
  constexpr bool CoarserOnRight = false;
  real_t a(1.), b(1.);
  if (!iCell_L.iOct().isIntermediate) // TODO: Really useful? Would give same result as computing mask values
  {
    const auto coeff = Theory_impl::template nonuniform_stencil_coeff<CoarserOnLeft>();
    f_L = coeff[IX]; f_C = coeff[IY]; f_R = coeff[IZ];
    if constexpr (zero_neighbors) return;
    phi_L = 0.0;
    phi_R = Ufulltree.at(iCell_R, Isolution);
  }
  else if (!iCell_R.iOct().isIntermediate)
  {
    const auto coeff = Theory_impl::template nonuniform_stencil_coeff<CoarserOnRight>();
    f_L = coeff[IX]; f_C = coeff[IY]; f_R = coeff[IZ];
    if constexpr (zero_neighbors) return;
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
      if constexpr (!zero_neighbors)
        phi_L = 0.0;
    } //else if (neighbor_mask_L < 1) a = 1;  // First-order reconstruction 
    else 
    {
      a = 1.0;
      if constexpr (!zero_neighbors)
        phi_L = Ufulltree.at(iCell_L, Isolution);
    }
    if (neighbor_mask_R <= 0.) 
    {
      b = mask / (mask - neighbor_mask_R);
      if constexpr (!zero_neighbors)
        phi_R = 0.0;
    } //else if (neighbor_mask_R < 1) b = 1;  // First-order reconstruction 
    else 
    {
      b = 1.0;
      if constexpr (!zero_neighbors)
        phi_R = Ufulltree.at(iCell_R, Isolution);
    }
    const auto coeff = Theory_impl::asymmetric_stencil_coeff(a, b);
    f_L = coeff[IX]; f_C = coeff[IY]; f_R = coeff[IZ];
  }
}

} //namespace dyablo
