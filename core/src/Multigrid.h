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
#include "utils/misc/dyablo_tuple.h"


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

template <typename Array_t, size_t N, std::size_t... I>
KOKKOS_INLINE_FUNCTION
decltype(auto) dyablo_at_fields_impl(Array_t& U, const CellIndex& iCell, const Kokkos::Array<int,N>& fields, std::index_sequence<I...>)
{
  return U.at(iCell, fields[I]...);
}

template <typename Array_t, size_t N>
KOKKOS_INLINE_FUNCTION
decltype(auto) dyablo_at_fields(Array_t& U, const CellIndex& iCell, const Kokkos::Array<int,N>& fields)
{
  static_assert(N > 0, "At least one field is required");
  return dyablo_at_fields_impl(U, iCell, fields, std::make_index_sequence<N>{});
}

template <typename Array_t, size_t N, std::size_t... I>
KOKKOS_INLINE_FUNCTION
decltype(auto) copy_fields_impl(Array_t& U, const CellIndex& iCell, const Kokkos::Array<int,N>& fields_src, const Kokkos::Array<int,N>& fields_dst, std::index_sequence<I...>)
{
  auto fields = U.at(iCell, fields_src[I]..., fields_dst[I]...);
  ((dyablo_tuple_get<I + sizeof...(I)>(fields) = dyablo_tuple_get<I>(fields)), ...);
}

template <typename Array_t, size_t N>
KOKKOS_INLINE_FUNCTION
decltype(auto) dyablo_copy_fields(Array_t& U, const CellIndex& iCell, const Kokkos::Array<int,N>& fields_src, const Kokkos::Array<int,N>& fields_dst)
{
  static_assert(N > 0, "At least one field is required");
  return copy_fields_impl(U, iCell, fields_src, fields_dst, std::make_index_sequence<N>{});
}

template <typename Array, std::size_t... I>
KOKKOS_INLINE_FUNCTION
decltype(auto) dyablo_tupleify_impl(Array& array, std::index_sequence<I...>)
{
  return dyablo_tuple_tie(array[I]...);
}

template <typename T, size_t N>
KOKKOS_INLINE_FUNCTION
decltype(auto) dyablo_tupleify(Kokkos::Array<T,N>& array)
{
  static_assert(N > 0, "At least one field is required");
  if constexpr (N == 1)
    return array[0];
  else
    return dyablo_tupleify_impl(array, std::make_index_sequence<N>{});
}

template <typename T, size_t N>
KOKKOS_INLINE_FUNCTION
decltype(auto) dyablo_tupleify(const Kokkos::Array<T,N>& array)
{
  if constexpr (N == 1)
    return array[0];
  else
    return dyablo_tupleify_impl(array, std::make_index_sequence<N>{});
}

template <typename T, std::size_t... I>
KOKKOS_INLINE_FUNCTION
void accumulate(Kokkos::Array<T, sizeof...(I)>& result,
                const Kokkos::Array<T, sizeof...(I)>& tmp,
                std::index_sequence<I...>)
{
  ((result[I] += tmp[I]), ...);
}

template <typename T, std::size_t N>
KOKKOS_INLINE_FUNCTION
void accumulate(Kokkos::Array<T, N>& result, const Kokkos::Array<T, N>& tmp)
{
  accumulate(result, tmp, std::make_index_sequence<N>{});
}

template <std::size_t... I>
KOKKOS_INLINE_FUNCTION
void multiply(Kokkos::Array<real_t, sizeof...(I)>& result, const real_t factor,
                std::index_sequence<I...>)
{
    ((result[I] *= factor), ...);
}

template <std::size_t N>
KOKKOS_INLINE_FUNCTION
void multiply(Kokkos::Array<real_t, N>& result, const real_t factor)
{
  multiply(result, factor, std::make_index_sequence<N>{});
}

template <std::size_t... I>
KOKKOS_INLINE_FUNCTION
void set(Kokkos::Array<real_t, sizeof...(I)>& result, const real_t factor,
                std::index_sequence<I...>)
{
    ((result[I] = factor), ...);
}

template <std::size_t N>
KOKKOS_INLINE_FUNCTION
void set(Kokkos::Array<real_t, N>& result, const real_t factor)
{
  set(result, factor, std::make_index_sequence<N>{});
}

enum class KernelMode {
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
enum class ResidualMode{ // Residual mode during Gauss-Seidel sweep
  NONE,
  WRITE, // Write residual to UserData
  REDUCE, // Only compute residual norm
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

constexpr int nLeaves_MG = 13;
constexpr int nIntermediates_MG = 7;
enum VarIndex_MG
{
  Irho, Iphi, Ifield, Isolution, Irhs, Iresidual, Imask, // leaves + inter
  Igx, Igy, Igz, Iphix, Iphiy, Iphiz // Only on leaves
};

//using FieldAccessor_MG = typename UserData_Impl::UserData_FieldAccessor_impl<false, nLeaves_MG>;
//using FieldAccessor_fulltree_MG = typename UserData_Impl::UserData_FieldAccessor_impl<true, nIntermediates_MG>;

enum Boundary{UNIGRID, INTERIOR, LEFT, RIGHT};

struct GhostCommPair {
  GhostCommunicator leaves;
  GhostCommunicator intermediates;
};

using level_t = uint8_t;
using Shape_t = UserData::Shape_t;
using CellIndex = typename ForeachCell::CellIndex;
using UniformIndices_t = Kokkos::Array<int, 3>;
using real_u_t = real_t; // Floating point type for the uniform grid.
using UniformView_t = Kokkos::View<real_u_t****, Kokkos::LayoutLeft>;
using MPI_Request_t = MpiComm::MPI_Request_t;

template<typename T>
class MPI_exchange
{
  using Buffer_t = Kokkos::View<T*>;
  using HostBuffer_t = Kokkos::View<T*, Kokkos::HostSpace>;
public:
  MPI_exchange(const MPI_exchange&) = delete;
  MPI_exchange& operator=(const MPI_exchange&) = delete;
  MPI_exchange(MPI_exchange&& other) noexcept = default;
  ~MPI_exchange(){clear();} // MPICH doesn't like when we do not free persistent comms
  MPI_exchange(const MpiComm& mpi_comm) : mpi_comm(mpi_comm)
  {}
  void clear()
  {
    for (auto& req : mpi_requests)
      if (req != MPI_REQUEST_NULL)
        MPI_Request_free(&req);

    this->mpi_requests.clear();
    #ifndef MPI_IS_CUDA_AWARE 
      this->recv_device.clear();
      this->recv_host.clear();
      this->send_device.clear();
      this->send_host.clear();
    #endif
  }
  // Core
  void irecv(const Buffer_t& recv_data, int rank, int tag)
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "irecv should not be called for single rank");
    #ifdef MPI_IS_CUDA_AWARE 
      this->mpi_requests.push_back(mpi_comm.MPI_Irecv( recv_data, rank, tag ));
    #else
      auto recv_data_host = Kokkos::create_mirror_view(recv_data);
      this->mpi_requests.push_back(mpi_comm.MPI_Irecv( recv_data_host, rank, tag ));
      this->recv_device.push_back(recv_data);
      this->recv_host.push_back(recv_data_host);
    #endif
  }
  void isend(const Buffer_t& send_data, int rank, int tag)
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "isend should not be called for single rank");
    #ifdef MPI_IS_CUDA_AWARE 
      this->mpi_requests.push_back(mpi_comm.MPI_Isend(send_data, rank, tag));
    #else
      auto send_data_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), send_data);
      this->mpi_requests.push_back(mpi_comm.MPI_Isend(send_data_host, rank, tag));
      this->send_host.push_back(send_data_host);
    #endif
  }

  void irecv_persist(const Buffer_t& recv_data, int rank, int tag = 0)
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "irecv should not be called for single rank");
    #ifdef MPI_IS_CUDA_AWARE 
      this->mpi_requests.push_back(mpi_comm.MPI_Recv_init( recv_data, rank, tag ));
    #else
      this->recv_device.push_back(recv_data);
      auto recv_data_host = Kokkos::create_mirror_view(recv_data);
      this->recv_host.push_back(recv_data_host);
      this->mpi_requests.push_back(mpi_comm.MPI_Recv_init( recv_host.back(), rank, tag ));
    #endif
  }
  void isend_persist(const Buffer_t& send_data, int rank, int tag = 0)
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "isend should not be called for single rank");
    #ifdef MPI_IS_CUDA_AWARE 
      this->mpi_requests.push_back(mpi_comm.MPI_Send_init( send_data, rank, tag ));
    #else
      this->send_device.push_back(send_data);
      auto send_data_host = Kokkos::create_mirror_view(send_data);
      this->send_host.push_back(send_data_host);
      this->mpi_requests.push_back(mpi_comm.MPI_Send_init( send_host.back(), rank, tag ));
    #endif
  }
  //
  void begin_exchange(
    const Buffer_t& send_data, const std::vector<int>& send_sizes, 
    const Buffer_t& recv_data, const std::vector<int>& recv_sizes, 
    int tag = 0)
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "begin_exchange should not be called for single rank");
    std::vector<int> send_sizes_offsets( mpi_size + 1 ), recv_sizes_offsets( mpi_size + 1 );
    std::exclusive_scan(send_sizes.begin(), send_sizes.end(), send_sizes_offsets.begin(), 0);
    std::exclusive_scan(recv_sizes.begin(), recv_sizes.end(), recv_sizes_offsets.begin(), 0);
    send_sizes_offsets.back() = send_sizes_offsets[mpi_size - 1] + send_sizes.back();
    recv_sizes_offsets.back() = recv_sizes_offsets[mpi_size - 1] + recv_sizes.back();

    this->irecv(recv_data, recv_sizes_offsets, tag);
    this->isend(send_data, send_sizes_offsets, tag);
  }

  void persistent_exchange(const Buffer_t& send_buffer, const Buffer_t& recv_buffer, int rank, int tag = 0)
  {
    this->irecv_persist(recv_buffer, rank, tag);
    this->isend_persist(send_buffer, rank, tag);
  }

  void begin_exchange(const Buffer_t& send_buffer, const Buffer_t& recv_buffer, int rank, int tag = 0)
  {
    this->irecv(recv_buffer, rank, tag);
    this->isend(send_buffer, rank, tag);
  }

  void irecv(const Buffer_t& recv_data, const std::vector<int>& recv_sizes_offsets, int tag)
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "irecv should not be called for single rank");
    for(int rank = 0; rank < mpi_size; rank++)
    {
      if( recv_sizes_offsets[rank] < recv_sizes_offsets[rank+1] )
      {
        auto recv_buffer = Kokkos::subview(recv_data, std::make_pair(recv_sizes_offsets[rank], recv_sizes_offsets[rank+1]));
        this->irecv(recv_buffer, rank, tag);
      }
    }
  }

  void irecv_persist(const Buffer_t& recv_data, const std::vector<int>& recv_sizes_offsets, int tag = 0)
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "irecv should not be called for single rank");
    for(int rank = 0; rank < mpi_size; rank++)
    {
      if( recv_sizes_offsets[rank] < recv_sizes_offsets[rank+1] )
      {
        auto recv_buffer = Kokkos::subview(recv_data, std::make_pair(recv_sizes_offsets[rank], recv_sizes_offsets[rank+1]));
        this->irecv_persist(recv_buffer, rank, tag);
      }
    }
  }

  void isend(const Buffer_t& send_data, const std::vector<int>& send_sizes_offsets, int tag)
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "isend should not be called for single rank");
    for(int rank = 0; rank < mpi_size; rank++)
    {
      if( send_sizes_offsets[rank] < send_sizes_offsets[rank+1] )
      {
        auto send_buffer = Kokkos::subview(send_data, std::make_pair(send_sizes_offsets[rank], send_sizes_offsets[rank+1]));
        this->isend(send_buffer, rank, tag);
      }
    }
  }
  void isend_persist(const Buffer_t& send_data, const std::vector<int>& send_sizes_offsets, int tag = 0)
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "isend should not be called for single rank");
    for(int rank = 0; rank < mpi_size; rank++)
    {
      if( send_sizes_offsets[rank] < send_sizes_offsets[rank+1] )
      {
        auto send_buffer = Kokkos::subview(send_data, std::make_pair(send_sizes_offsets[rank], send_sizes_offsets[rank+1]));
        this->isend_persist(send_buffer, rank, tag);
      }
    }
  }

  void startall()
  {
    if(this->mpi_requests.size() == 0) return;

    #ifndef MPI_IS_CUDA_AWARE 
    for (size_t i = 0; i < this->send_host.size(); i++)
    {
      Kokkos::deep_copy(this->send_host[i], this->send_device[i]);
    }
    #endif
    this->mpi_comm.MPI_Startall(this->mpi_requests.size(), this->mpi_requests.data());
  }

  void waitall()
  {
    this->mpi_comm.MPI_Waitall(this->mpi_requests.size(), this->mpi_requests.data());
    #ifndef MPI_IS_CUDA_AWARE 
      for (size_t i = 0; i < this->recv_device.size(); i++)
      {
        Kokkos::deep_copy(this->recv_device[i], this->recv_host[i]);
      }
    #endif
    mpi_requests.clear();
    send_host.clear();
    recv_host.clear();
    recv_device.clear();  
  }

  void waitall_persist()
  {
    this->mpi_comm.MPI_Waitall(this->mpi_requests.size(), this->mpi_requests.data());
    #ifndef MPI_IS_CUDA_AWARE 
      for (size_t i = 0; i < this->recv_device.size(); i++)
        Kokkos::deep_copy(this->recv_device[i], this->recv_host[i]);
    #endif  
  }

private:
  std::vector<Buffer_t> recv_device, send_device;
  std::vector<HostBuffer_t> send_host, recv_host;
  std::vector<MPI_Request_t> mpi_requests;
  MpiComm mpi_comm;
};


enum VarIndex_uniform{Sol,Res,Rhs,Mask,Mask_coarse,COUNT_uniform};
enum class CoarseGridMPI {Replicated, NodeAgglomerated, SpatiallyAgglomerated };

template<bool mask_filter, typename T>
KOKKOS_INLINE_FUNCTION
bool masked_cell(const T mask)
{
  if constexpr (mask_filter)
    return mask <= 0;
  else
    return false;
}

template<bool mask_filter, typename Array_t>
KOKKOS_INLINE_FUNCTION
bool masked_cell(const Array_t& U, const CellIndex& iCell)
{
  if constexpr (mask_filter)
    return U.at(iCell, Imask) <= 0;
  else
    return false;
}

template<bool mask_filter, bool mask_coarse = false, typename Array_t>
KOKKOS_INLINE_FUNCTION
bool masked_cell(const Array_t& grid, const int i, const int j, const int k)
{
  if constexpr (mask_filter)
  {
    if constexpr (mask_coarse)
      return grid(i, j, k, Mask_coarse) <= 0;
    else
      return grid(i, j, k, Mask) <= 0;
  }
  else
    return false;
}

class UniformGrid {
public:
  static constexpr auto mpi_strategy = CoarseGridMPI::NodeAgglomerated;
  static constexpr int level_min = 2; // Minimum supported level
  static constexpr uint8_t max_tmp_fields = 2; // Maximum number of fields which can be transfered at once to the Uniform grid
  UniformGrid() = default;
  UniformGrid(IterationSpace_levels& iterationspace_levels, const level_t level_coarse, const level_t level_nompi, const Shape_t& iter_space, const Kokkos::Array<bool, 3>& periodic, 
    const real_u_t xmin, const real_u_t xmax, const real_u_t ymin, const real_u_t ymax, const real_u_t zmin, const real_u_t zmax, 
    const MpiComm& mpi_comm)
   :  periodic(periodic), xmin(xmin), xmax(xmax), ymin(ymin), ymax(ymax), zmin(zmin), zmax(zmax), level_nompi(level_nompi),
      mpi_comm(mpi_comm), comm_coarse_to_unigrid(mpi_comm), comm_unigrid_to_coarse(mpi_comm)
  {
    const uint32_t bx = iter_space.bx;
    DYABLO_ASSERT_HOST_DEBUG( bx % 2 == 0, "bx should be even" );
    DYABLO_ASSERT_HOST_DEBUG( bx == iter_space.by, "bx should be equal to by" );
    DYABLO_ASSERT_HOST_DEBUG( bx == iter_space.bz, "bx should be equal to bz" );
    this->level_max = level_coarse + Kokkos::log2( bx ) - 1;
    DYABLO_ASSERT_HOST_DEBUG( this->level_max >= 2, "Max level of Uniform grid cannot be smaller than 2." );
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();

    // MPI Ranks
    set_ntasks_per_level(level_nompi);
    set_neighbouring_ranks_per_level(level_nompi);    

    // Unigrid
    std::vector<UniformView_t> uniform_grids(this->level_max + 1);
    for (level_t level = 0; level <= level_max; level++)
    {
      uint32_t nCells_1d = 1 << level;
      if (ntasks_per_level[level] > 1)
        nCells_1d = nCells_1d/std::cbrt(ntasks_per_level[level]) + 2;

      uniform_grids[level] = UniformView_t("UniformGrid", nCells_1d, nCells_1d, nCells_1d, VarIndex_uniform::COUNT_uniform );
      if (mpi_rank == 0) printf("UniformGrid: Level %d ncells_1d %d ntasks %d\n", level, nCells_1d, ntasks_per_level[level]);
    }
    this->uniform_grids = uniform_grids;
  
    constexpr bool with_leaves_local = true;
    constexpr bool without_leaves_ghost = false;
    constexpr bool with_intermediates_local = true;
    constexpr bool without_intermediates_ghost = false;
    const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level_coarse, iter_space);

    const int ncells_1d = uniform_grids[level_max].extent(0);
    const int ncells_tot_unigrid = ncells_1d*ncells_1d*ncells_1d;
    const int ncells_tot_coarse = iter_space_level.iOct_count()*iter_space_level.bx()*iter_space_level.by()*iter_space_level.bz();
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    int ncells_buffer = ncells_tot_unigrid*max_tmp_fields;
    if (mpi_size > 1)
    {
      set_offsets_exchanges();
      // Ensure that for very small boxes, buffer are large enough
      int ntasks_gather(0);
      for (int level = level_max; level >= level_min; level--)
      {
        const int ntasks_fine = this->ntasks_at_level(level);
        const int ntasks_coarse = this->ntasks_at_level(level-1);
        if (ntasks_fine > ntasks_coarse)
        {
          ntasks_gather = ntasks_coarse;
          break;
        }
      }
      const int ncells_offsets = this->get_offset_exchange(level_max+1) + 9*ntasks_gather*ntasks_gather*ntasks_gather;
      ncells_buffer = (ncells_buffer > ncells_offsets) ? ncells_buffer : ncells_offsets;
    }
    
    // TODO: Maybe keep two buffers for indices, but only one for data, with size uniform_grid_max + send_from_amr?
    Kokkos::View<int*> send_indices("send_indices", ncells_tot_coarse);
    Kokkos::View<real_u_t*> send_data("send_data", ncells_tot_coarse*max_tmp_fields);
    Kokkos::View<int*> recv_indices("recv indices", ncells_tot_unigrid);
    Kokkos::View<real_u_t*> buffer_data("recv data", ncells_buffer);
    this->send_indices = send_indices;
    this->send_data = send_data;
    this->recv_indices = recv_indices;
    this->buffer_data = buffer_data;

    // Fill ghost views
    // Create vector of view/array to keep data
    if (mpi_strategy == CoarseGridMPI::Replicated)
      return;
    
    std::vector<Kokkos::Array<int,3>> boundary(level_max+1, {Boundary::UNIGRID, Boundary::UNIGRID, Boundary::UNIGRID});
    for (level_t level = level_nompi + 1; level <= level_max; level++)
    {
      const int tasks = ntasks_per_level[level];
      if ((mpi_rank >= tasks) || (tasks == 1))
        continue;
      const int ntasks_1d = std::cbrt(tasks);
      const int iz = mpi_rank / (ntasks_1d*ntasks_1d);
      const int iy = (mpi_rank - iz *ntasks_1d*ntasks_1d) / ntasks_1d;
      const int ix = mpi_rank - iz * ntasks_1d* ntasks_1d - iy * ntasks_1d;
      boundary[level][IX] = (ix == 0) ? Boundary::LEFT : (ix == (ntasks_1d - 1)) ? Boundary::RIGHT : Boundary::INTERIOR;
      boundary[level][IY] = (iy == 0) ? Boundary::LEFT : (iy == (ntasks_1d - 1)) ? Boundary::RIGHT : Boundary::INTERIOR;
      boundary[level][IZ] = (iz == 0) ? Boundary::LEFT : (iz == (ntasks_1d - 1)) ? Boundary::RIGHT : Boundary::INTERIOR;
    }
    this->boundary = boundary;
    // TODO: Add non-periodic
    initialise_persistent_comms();

  };
  ~UniformGrid() = default;

  void initialise_persistent_comms()
  {
    this->comm_faces.reserve(this->level_max + 1);
    this->comm_coloured_faces.reserve(this->level_max + 1);
    this->comm_edges_and_corners.reserve(this->level_max + 1);
    this->comm_gather.reserve(this->level_max + 1);
    this->comm_scatter.reserve(this->level_max + 1);
    for (int level = 0; level <= this->level_max; level++)
    { 
      this->comm_faces.emplace_back(mpi_comm);
      this->comm_coloured_faces.emplace_back(mpi_comm);
      this->comm_edges_and_corners.emplace_back(mpi_comm);
      this->comm_gather.emplace_back(mpi_comm);
      this->comm_scatter.emplace_back(mpi_comm);
    }

    for (int level = this->level_min; level <= this->level_max; level++)
    {
      this->persistent_faces<false>(level); // Full faces // TODO: Use partitionned for faces ?
      this->persistent_faces<true>(level);  // Coloured faces
      this->persistent_edges_and_corners(level);
    }
    for (int level = this->level_min; level < this->level_max; level++)
    {
      const int ntasks_fine = this->ntasks_at_level(level+1);
      const int ntasks_coarse = this->ntasks_at_level(level);
      if (ntasks_fine > ntasks_coarse)
      {
        this->persistent_gather(level);
        this->persistent_scatter(level);
      }
    }
  }

  void reset_mask()
  {
    constexpr real_u_t minus_one = -1.;
    for (int level = level_min; level <= level_max; level++)
    {
      auto mask_view = Kokkos::subview(uniform_grids[level], Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL(), std::make_pair(uint8_t(Mask), uint8_t(Mask_coarse+1)));
      Kokkos::deep_copy(mask_view, minus_one);
    }
  }

  void set_offsets_exchanges()
  {
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    std::vector<int> offset_level_exchange(this->level_max + 2);
    int offset(0);
    for (int level = level_min; level < this->level_max + 1; level++)
    {
      const int ntasks = this->ntasks_at_level(level);
      if (mpi_rank >= ntasks || ntasks == 1) continue;
      const bool has_ghosts = (ntasks > 1);
      const int N = this->uniform_grids[level].extent(0) - 2*has_ghosts;
      offset += 2*(6*N*N + 12*N + 8); // x2 because send and recv buffers
      offset_level_exchange[level+1] = offset;
    }
    this->offset_level_exchange = offset_level_exchange;
  }

  void set_ntasks_per_level(const int level_nompi)
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    if (mpi_size == 1)
    {
      set_ntasks_to_one();
      return;
    }

    switch (mpi_strategy)
    {
      case CoarseGridMPI::Replicated:
        set_ntasks_to_one();
        break;
      case CoarseGridMPI::NodeAgglomerated:
        set_ntasks_agglomerated(level_nompi);
        break;
      default:
        throw std::runtime_error("Unsupported MPI strategy");
    }
  }

  void set_ntasks_to_one()
  {
    std::vector<int> ntasks_per_level(this->level_max + 1, 1);
    this->ntasks_per_level = ntasks_per_level;
  }
  void set_ntasks_agglomerated(const int level_nompi)
  {
    int mpi_size = mpi_comm.MPI_Comm_size();
    int level_rank_max = std::log2(mpi_size) / 3.;

    if (level_nompi >= this->level_max || level_rank_max == 0)
    {
      set_ntasks_to_one();
      return;
    }

    int level_diff = level_max - level_nompi;
    const int level_ntasks = std::min(level_rank_max, level_diff); // Ensure that ntasks cannot increase by more than 8 per level
    std::vector<int> ntasks_per_level(level_max + 1, 1);
    for (int level = level_nompi + 1; level <= level_max; level++)
    {  
      const int level_nrank = (level - level_nompi)*level_ntasks/(level_max - level_nompi + 1) + 1;
      ntasks_per_level[level] = 1 << (3*level_nrank);
    }
    this->ntasks_per_level = ntasks_per_level;
  }

  void set_neighbouring_ranks_per_level(const int level_nompi)
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    if (mpi_size == 1 || mpi_strategy == CoarseGridMPI::Replicated)
      return;
    
    std::vector<std::array<int,27>> neighbouring_ranks_per_level(this->level_max + 1);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    const int ntasks = this->ntasks_at_level(this->level_max);
    int dim = 3;
    uint32_t ix = morton_extract_coord<IX>(dim, mpi_rank);
    uint32_t iy = morton_extract_coord<IY>(dim, mpi_rank);
    uint32_t iz = morton_extract_coord<IZ>(dim, mpi_rank);
    if (mpi_rank < ntasks)
    {
      for (level_t level = level_nompi + 1; level <= this->level_max; level++)
      {
        int nranks_1d = std::cbrt(ntasks_per_level[level]);
        for (int dz = -1; dz <= 1; dz++)
        for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
        {
          int ix_n = (ix + dx + nranks_1d) % nranks_1d;
          int iy_n = (iy + dy + nranks_1d) % nranks_1d;
          int iz_n = (iz + dz + nranks_1d) % nranks_1d;
          int rank_n = compute_morton_key(ix_n, iy_n, iz_n);
          neighbouring_ranks_per_level[level][(dz+1)*9 + (dy+1)*3 + (dx+1)] = rank_n;
        }
      }
    }
    this->neighbouring_ranks_per_level = neighbouring_ranks_per_level;
  }

  template<bool is_coloured = false>
  void exchange_faces(const int level)
  {
    start_exchange_faces<is_coloured>(level);
    finalise_exchange_faces<is_coloured>(level);
  }
  void exchange_all(const int level)
  {
    start_exchange_all(level);
    finalise_exchange_all(level);
  }
  void exchange_gather(const int level)
  {
    start_exchange_gather(level);
    finalise_exchange_gather(level);
  }
  void exchange_scatter(const int level)
  {
    start_exchange_scatter(level);
    finalise_exchange_scatter(level);
  }

  // Gather exchanges are done synchronously
  template<int Index_src, int Index_dst>
  void gather(const int level)
  {
    pack_gather<Index_src, Index_dst>(level);
    Kokkos::fence();
    exchange_gather(level);
    unpack_gather<Index_src, Index_dst>(level);
  }

  // Scatter exchanges are done synchronously
  template<int Index>
  void scatter(const int level)
  {
    pack_scatter<Index>(level);
    Kokkos::fence();
    exchange_scatter(level);
    unpack_scatter<Index>(level);
  }

  void start_exchange_all(const int level)
  {
    start_exchange_faces(level);
    start_exchange_edges_and_corners(level);
  }

    template<bool is_coloured = false>
  void start_exchange_faces(const int level)
  {
    const int ntasks = this->ntasks_at_level(level);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks == 1 || mpi_rank >= ntasks) return;

    if constexpr (is_coloured)
      this->comm_coloured_faces[level].startall();
    else
      this->comm_faces[level].startall();
  }
  void start_exchange_edges_and_corners(const int level)
  {
    const int ntasks = this->ntasks_at_level(level);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks == 1 || mpi_rank >= ntasks) return;
    this->comm_edges_and_corners[level].startall();
  }
  void start_exchange_gather(const int level)
  {
    const int ntasks = this->ntasks_at_level(level+1);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks == 1 || mpi_rank >= ntasks) return;
    this->comm_gather[level].startall();
  }
  void start_exchange_scatter(const int level)
  {
    const int ntasks = this->ntasks_at_level(level+1);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks == 1 || mpi_rank >= ntasks) return;
    this->comm_scatter[level].startall();
  }

  template<bool is_coloured = false>
  void finalise_exchange_faces(const int level)
  {
    if constexpr (is_coloured)
      this->comm_coloured_faces[level].waitall_persist();
    else
      this->comm_faces[level].waitall_persist();
  }

  void finalise_exchange_all(const int level)
  {
    this->comm_faces[level].waitall_persist();
    this->comm_edges_and_corners[level].waitall_persist();
  }

  void finalise_exchange_gather(const int level)
  {
    this->comm_gather[level].waitall_persist();
  }

  void finalise_exchange_scatter(const int level)
  {
    this->comm_scatter[level].waitall_persist();
  }

  void finalise_exchange_unigrid_to_coarse(const int level)
  {
    this->comm_unigrid_to_coarse.waitall_persist();
  }
  void exchange_coarse_to_unigrid()
  {
    this->comm_coarse_to_unigrid.startall();
    this->comm_coarse_to_unigrid.waitall_persist();
  }
  void exchange_unigrid_to_coarse()
  {
    this->comm_unigrid_to_coarse.startall();
    this->comm_unigrid_to_coarse.waitall_persist();
  }

  template<int Index>
  void pack_all(const int level)
  {
    const int ntasks = this->ntasks_at_level(level);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks == 1 || mpi_rank >= ntasks) return;

    auto grid = this->uniform_grids[level];
    const int N = grid.extent(0) - 2;
    const int offset_level = this->get_offset_exchange(level);
    const int ncells_faces = 6*N*N;
    const int ncells_edges = 12*N;
    auto send_data = Kokkos::subview(this->buffer_data, std::make_pair(offset_level, offset_level + 6*N*N + 12*N + 8));
    Kokkos::parallel_for("Pack all", 6*N*N + 12*N + 8,
      KOKKOS_LAMBDA(const int index)
    { 
      int x(0), y(0), z(0);
      if (index < ncells_faces) // Faces
      {
        const int face = index / (N*N);
        const int idx = index % (N*N);
        const int j = idx / N;
        int i = idx - j*N;
        switch (face) 
        {
          case 0: x = 1; y = i + 1; z = j + 1; break;
          case 1: x = N; y = i + 1; z = j + 1; break;
          case 2: x = i + 1; y = 1; z = j + 1; break;
          case 3: x = i + 1; y = N; z = j + 1; break;
          case 4: x = i + 1; y = j + 1; z = 1; break;
          case 5: x = i + 1; y = j + 1; z = N; break;
        }
      }
      else
      {
        int idx = index - ncells_faces;
        if (idx < ncells_edges) // Edges
        {
          const int i = idx % N;
          idx /= N;
          switch (idx) 
          {
            case 0 : x = 1; y = 1; z = i + 1; break;
            case 1 : x = N; y = 1; z = i + 1; break;
            case 2 : x = 1; y = N; z = i + 1; break;
            case 3 : x = N; y = N; z = i + 1; break;
            case 4 : x = 1; y = i + 1; z = 1; break;
            case 5 : x = N; y = i + 1; z = 1; break;
            case 6 : x = 1; y = i + 1; z = N; break;
            case 7 : x = N; y = i + 1; z = N; break;
            case 8 : x = i + 1; y = 1; z = 1; break;
            case 9 : x = i + 1; y = N; z = 1; break;
            case 10: x = i + 1; y = 1; z = N; break;
            case 11: x = i + 1; y = N; z = N; break;
          }
        }
        else // Corners
        {
          idx -= ncells_edges;
          switch (idx) 
          {
            case 0: x = 1; y = 1; z = 1; break;
            case 1: x = N; y = 1; z = 1; break;
            case 2: x = 1; y = N; z = 1; break;
            case 3: x = N; y = N; z = 1; break;
            case 4: x = 1; y = 1; z = N; break;
            case 5: x = N; y = 1; z = N; break;
            case 6: x = 1; y = N; z = N; break;
            case 7: x = N; y = N; z = N; break;
          }
        } 
      }
      send_data[index] = grid(x, y, z, Index);
    });
  }
  template<int Index>
  void unpack_all(const int level)
  {
    const int ntasks = this->ntasks_at_level(level);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks == 1 || mpi_rank >= ntasks) return;

    auto grid = this->uniform_grids[level];
    const int N = grid.extent(0) - 2;
    const int offset_level = this->get_offset_exchange(level);
    const int offset_send = 6*N*N + 12*N + 8;
    const int ncells_faces = 6*N*N;
    const int ncells_edges = 12*N;
    auto recv_data = Kokkos::subview(this->buffer_data, std::make_pair(offset_level + offset_send, offset_level + 2*offset_send));
    Kokkos::parallel_for("Unpack all", 6*N*N + 12*N + 8,
      KOKKOS_LAMBDA(const int index)
    { 
      int x(0), y(0), z(0);
      if (index < ncells_faces) // Faces
      {
        const int face = index / (N*N);
        const int idx = index % (N*N);
        const int j = idx / N;
        int i = idx - j*N;
        switch (face) 
        {
          case 1: x = 0;     y = i + 1; z = j + 1; break;
          case 0: x = N + 1; y = i + 1; z = j + 1; break;
          case 3: x = i + 1; y = 0;     z = j + 1; break;
          case 2: x = i + 1; y = N + 1; z = j + 1; break;
          case 5: x = i + 1; y = j + 1; z = 0;     break;
          case 4: x = i + 1; y = j + 1; z = N + 1; break;
        }
      }
      else
      {
        int idx = index - ncells_faces;
        if (idx < ncells_edges) // Edges
        {
          const int i = idx % N;
          idx /= N;
          switch (idx) 
          {
            case 3 : x = 0;     y = 0;     z = i + 1; break;
            case 2 : x = N + 1; y = 0;     z = i + 1; break;
            case 1 : x = 0;     y = N + 1; z = i + 1; break;
            case 0 : x = N + 1; y = N + 1; z = i + 1; break;
            case 7 : x = 0;     y = i + 1; z = 0;     break;
            case 6 : x = N + 1; y = i + 1; z = 0;     break;
            case 5 : x = 0;     y = i + 1; z = N + 1; break;
            case 4 : x = N + 1; y = i + 1; z = N + 1; break;
            case 11: x = i + 1; y = 0;     z = 0;     break;
            case 10: x = i + 1; y = N + 1; z = 0;     break;
            case 9 : x = i + 1; y = 0;     z = N + 1; break;
            case 8 : x = i + 1; y = N + 1; z = N + 1; break;
          }
        }
        else // Corners
        {
          idx -= ncells_edges;
          switch (idx) 
          {
            case 7: x = 0;     y = 0;     z = 0;     break;
            case 6: x = N + 1; y = 0;     z = 0;     break;
            case 5: x = 0;     y = N + 1; z = 0;     break;
            case 4: x = N + 1; y = N + 1; z = 0;     break;
            case 3: x = 0;     y = 0;     z = N + 1; break;
            case 2: x = N + 1; y = 0;     z = N + 1; break;
            case 1: x = 0;     y = N + 1; z = N + 1; break;
            case 0: x = N + 1; y = N + 1; z = N + 1; break;
          }
        } 
      }
      grid(x, y, z, Index) = recv_data[index];
    });
  }

  // Colours: -1 (none), 0 (red), 1 (black)
  template<int Index, int colour = -1>
  void pack_faces(const int level)
  {
    const int ntasks = this->ntasks_at_level(level);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks == 1 || mpi_rank >= ntasks) return;

    auto grid = this->uniform_grids[level];
    const int N = grid.extent(0) - 2;
    const int ncells = (colour == -1) ? 6*N*N : 3*N*N;
    const int offset_level = this->get_offset_exchange(level);
    auto send_data = Kokkos::subview(this->buffer_data, std::make_pair(offset_level, offset_level + ncells));
    Kokkos::parallel_for("Pack faces", ncells,
      KOKKOS_LAMBDA(const int index)
    { 
      int idx = index;
      if constexpr (colour >= 0)
        idx *= 2;
      const int face = idx / (N*N);
      idx = idx % (N*N);
      const int j = idx / N;
      int i = idx - j*N;
      if constexpr (colour >= 0)
        i += (j + colour + face) % 2;
      int x(0), y(0), z(0);
      switch (face) 
      {
        case 0: x = 1; y = i + 1; z = j + 1; break;
        case 1: x = N; y = i + 1; z = j + 1; break;
        case 2: x = i + 1; y = 1; z = j + 1; break;
        case 3: x = i + 1; y = N; z = j + 1; break;
        case 4: x = i + 1; y = j + 1; z = 1; break;
        case 5: x = i + 1; y = j + 1; z = N; break;
      }
      send_data[index] = grid(x, y, z, Index);
    });
  }
  template<int Index, int colour = -1>
  void unpack_faces(const int level)
  {
    const int ntasks = this->ntasks_at_level(level);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks == 1 || mpi_rank >= ntasks) return;

    auto grid = this->uniform_grids[level];
    const int N = grid.extent(0) - 2;
    const int ncells = (colour == -1) ? 6*N*N : 3*N*N;
    const int offset_send = 6*N*N + 12*N + 8;
    const int offset_level = this->get_offset_exchange(level);
    auto recv_data = Kokkos::subview(this->buffer_data, std::make_pair(offset_level + offset_send, offset_level + offset_send + ncells));
    Kokkos::parallel_for("Unpack faces", ncells,
      KOKKOS_LAMBDA(const int index)
    { 
      int idx = index;
      if constexpr (colour >= 0)
        idx *= 2;
      const int face = idx / (N*N);
      idx = idx % (N*N);
      const int j = idx / N;
      int i = idx - j*N;
      if constexpr (colour >= 0)
        i += (j + colour + face) % 2;
      int x(0), y(0), z(0);
      switch (face) 
      {
        // Case switched w.r.t packing, because send_left -> recv_right from a given neighbour
        // Has to be compliant with case where both neighbours are the same.
        case 1: x = 0;     y = i + 1; z = j + 1; break;
        case 0: x = N + 1; y = i + 1; z = j + 1; break;
        case 3: x = i + 1; y = 0;     z = j + 1; break;
        case 2: x = i + 1; y = N + 1; z = j + 1; break;
        case 5: x = i + 1; y = j + 1; z = 0;     break;
        case 4: x = i + 1; y = j + 1; z = N + 1; break;
      }
      grid(x, y, z, Index) = recv_data[index];
    });
  }
  template<int Index>
  void pack_edges_and_corners(const int level)
  {
    const int ntasks = this->ntasks_at_level(level);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks == 1 || mpi_rank >= ntasks) return;

    auto grid = this->uniform_grids[level];
    const int N = grid.extent(0) - 2;
    const int offset_level = this->get_offset_exchange(level);
    const int offset_faces = 6*N*N;
    auto send_data = Kokkos::subview(this->buffer_data, std::make_pair(offset_level + offset_faces, offset_level + offset_faces + 12*N + 8));
    Kokkos::parallel_for("Pack edges/corners", 12*N + 8,
      KOKKOS_LAMBDA(const int index)
    {
      int x(0), y(0), z(0);
      if (index < 12*N) // Edges
      {
        const int edge = index / N;
        const int i = index % N;
        switch (edge) 
        {
          case 0 : x = 1; y = 1; z = i + 1; break;
          case 1 : x = N; y = 1; z = i + 1; break;
          case 2 : x = 1; y = N; z = i + 1; break;
          case 3 : x = N; y = N; z = i + 1; break;
          case 4 : x = 1; y = i + 1; z = 1; break;
          case 5 : x = N; y = i + 1; z = 1; break;
          case 6 : x = 1; y = i + 1; z = N; break;
          case 7 : x = N; y = i + 1; z = N; break;
          case 8 : x = i + 1; y = 1; z = 1; break;
          case 9 : x = i + 1; y = N; z = 1; break;
          case 10: x = i + 1; y = 1; z = N; break;
          case 11: x = i + 1; y = N; z = N; break;
        }
      }
      else // Corners
      {
        const int corner = index - 12*N;
        switch (corner) 
        {
          case 0: x = 1; y = 1; z = 1; break;
          case 1: x = N; y = 1; z = 1; break;
          case 2: x = 1; y = N; z = 1; break;
          case 3: x = N; y = N; z = 1; break;
          case 4: x = 1; y = 1; z = N; break;
          case 5: x = N; y = 1; z = N; break;
          case 6: x = 1; y = N; z = N; break;
          case 7: x = N; y = N; z = N; break;
        }
      }
      send_data[index] = grid(x, y, z, Index);
    });
  }
  template<int Index>
  void unpack_edges_and_corners(const int level)
  {
    const int ntasks = this->ntasks_at_level(level);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks == 1 || mpi_rank >= ntasks) return;

    auto grid = this->uniform_grids[level];
    const int N = grid.extent(0) - 2;
    const int offset_level = this->get_offset_exchange(level);
    const int offset_faces = 6*N*N;
    const int offset_send = 6*N*N + 12*N + 8;
    auto recv_data = Kokkos::subview(this->buffer_data, std::make_pair(offset_level + offset_send + offset_faces, offset_level + offset_send + offset_faces + 12*N + 18));
    Kokkos::parallel_for("Unpack edges/corners", 12*N + 8,
      KOKKOS_LAMBDA(const int index)
    {
      int x(0), y(0), z(0);
      if (index < 12*N) // Edges
      {
        const int edge = index / N;
        const int i = index % N;
        switch (edge) 
        {
          case 3 : x = 0;     y = 0;     z = i + 1; break;
          case 2 : x = N + 1; y = 0;     z = i + 1; break;
          case 1 : x = 0;     y = N + 1; z = i + 1; break;
          case 0 : x = N + 1; y = N + 1; z = i + 1; break;
          case 7 : x = 0;     y = i + 1; z = 0;     break;
          case 6 : x = N + 1; y = i + 1; z = 0;     break;
          case 5 : x = 0;     y = i + 1; z = N + 1; break;
          case 4 : x = N + 1; y = i + 1; z = N + 1; break;
          case 11: x = i + 1; y = 0;     z = 0;     break;
          case 10: x = i + 1; y = N + 1; z = 0;     break;
          case 9 : x = i + 1; y = 0;     z = N + 1; break;
          case 8 : x = i + 1; y = N + 1; z = N + 1; break;
        }
      }
      else // Corners
      {
        const int corner = index - 12*N;
        switch (corner) 
        {
          case 7: x = 0;     y = 0;     z = 0;     break;
          case 6: x = N + 1; y = 0;     z = 0;     break;
          case 5: x = 0;     y = N + 1; z = 0;     break;
          case 4: x = N + 1; y = N + 1; z = 0;     break;
          case 3: x = 0;     y = 0;     z = N + 1; break;
          case 2: x = N + 1; y = 0;     z = N + 1; break;
          case 1: x = 0;     y = N + 1; z = N + 1; break;
          case 0: x = N + 1; y = N + 1; z = N + 1; break;
        }
      }
      grid(x, y, z, Index) = recv_data[index];
    });
  }

  template<int Index_src, int Index_dst>
  void pack_gather(const int level)
  {
    const int ntasks_fine = this->ntasks_at_level(level+1);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (mpi_rank >= ntasks_fine) return;  

    const int ntasks = this->ntasks_at_level(level);
    auto grid = this->uniform_grids[level];
    const int has_ghost = (ntasks > 1);
    int N = grid.extent(0) / 2 - has_ghost;  
    const int cube_x = mpi_rank % 2;
    const int cube_y = (mpi_rank / 2) % 2;
    const int cube_z = (mpi_rank / 4) % 2;      
    auto send_grid = Kokkos::subview(grid, 
                        std::make_pair(has_ghost + N*cube_x, has_ghost + N*(cube_x+1)), 
                        std::make_pair(has_ghost + N*cube_y, has_ghost + N*(cube_y+1)), 
                        std::make_pair(has_ghost + N*cube_z, has_ghost + N*(cube_z+1)), 
                        Index_src);
    const int offset_max = this->get_offset_exchange(this->get_level_max()+1);
    auto send_data = Kokkos::subview(this->buffer_data, std::make_pair(offset_max + 8*N*N*N, offset_max + 9*N*N*N));
    Kokkos::parallel_for("Pack gather", N*N*N,
      KOKKOS_LAMBDA (const int index)
    {
      const int k = index / (N*N);
      const int j = (index - k*N*N)/N;
      const int i = index - k*N*N - j*N;
      send_data(index) = send_grid(i, j, k);
    });
  }

  template<int Index_src, int Index_dst>
  void unpack_gather(const int level)
  {
    const int ntasks = this->ntasks_at_level(level);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (mpi_rank >= ntasks) return;  

    auto grid = this->uniform_grids[level];
    const int has_ghost = (ntasks > 1);
    int N = grid.extent(0) / 2 - has_ghost;  
    auto recv_grid = Kokkos::subview(grid, 
                      std::make_pair(has_ghost, has_ghost + N), 
                      std::make_pair(has_ghost, has_ghost + N), 
                      std::make_pair(has_ghost, has_ghost + N), 
                      Index_dst);
    const int offset_max = this->get_offset_exchange(this->get_level_max()+1);
    auto recv_data = Kokkos::subview(this->buffer_data, std::make_pair(offset_max, offset_max + 8*N*N*N));                      
    Kokkos::parallel_for("Unpack gather", 8*N*N*N,
      KOKKOS_LAMBDA(const int index)
    {
      const int cube = index / (N*N*N);
      const int cube_z = cube / 4;
      const int cube_y = (cube / 2) % 2;
      const int cube_x = cube % 2;
      const int idx = index % (N*N*N);
      const int k = idx / (N*N);
      const int j = (idx - k*N*N)/N;
      const int i = idx - k*N*N - j*N;
      recv_grid( cube_x * N + i, cube_y * N + j, cube_z * N + k) = recv_data(index);
    });
  }

  template<int Index>
  void pack_scatter(const int level)
  {
    const int ntasks = this->ntasks_at_level(level);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (mpi_rank >= ntasks) return;

    const int has_ghosts = (ntasks > 1);
    const auto grid_coarse = this->uniform_grids[level];
    const int N = grid_coarse.extent(0) - 2*has_ghosts;
    const int M = N/2 + 2; // Size to send to each rank

    const int offset_max = this->get_offset_exchange(this->get_level_max()+1);
    auto send_buffer = Kokkos::subview(this->buffer_data, std::make_pair(offset_max, offset_max + 8*M*M*M));
    Kokkos::parallel_for("Pack scatter", 8*M*M*M,
      KOKKOS_LAMBDA(int index) 
    {
      const int cube = index / (M*M*M);
      const int cube_z = cube / 4;
      const int cube_y = (cube / 2) % 2;
      const int cube_x = cube % 2;
      index = index % (M*M*M);
      int k = index / (M*M);
      int j = (index - k*M*M)/M;
      int i = index - k*M*M - j*M;
      if (has_ghosts)
      {
        k += cube_z*N/2;
        j += cube_y*N/2;
        i += cube_x*N/2;
      }
      else // Only 1 task
      {
        k += cube_z*N/2 - 1;
        j += cube_y*N/2 - 1;
        i += cube_x*N/2 - 1;
        if (k == -1)
          k = N - 1;
        else if (k == N)
          k = 0;
        if (j == -1)
          j = N - 1;
        else if (j == N)
          j = 0;
        if (i == -1)
          i = N - 1;
        else if (i == N)
          i = 0;
      }
      send_buffer(index + cube*M*M*M) = grid_coarse(i, j, k, Index);
    });
  }

  template<int Index>
  void unpack_scatter(const int level)
  {
    const int ntasks_fine = this->ntasks_at_level(level+1);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (mpi_rank >= ntasks_fine) return;

    // Scatter data from 1 rank into 8, accounting for ghosts, therefore needs overlap.
    const int ntasks = this->ntasks_at_level(level);
    const int has_ghosts = (ntasks > 1);
    const auto grid_coarse = this->uniform_grids[level];
    const int N = grid_coarse.extent(0) - 2*has_ghosts;
    const int M = N/2 + 2; // Size to send to each rank
    const int offset_max = this->get_offset_exchange(this->get_level_max()+1);
    auto recv_buffer = Kokkos::subview(this->buffer_data, std::make_pair(offset_max + 8*M*M*M, offset_max + 9*M*M*M));

    Kokkos::parallel_for("Unpack scatter", M*M*M,
      KOKKOS_LAMBDA(int index) 
    {
      int k = index / (M*M);
      int j = (index - k*M*M)/M;
      int i = index - k*M*M - j*M;
      const int cube_z = (mpi_rank / 4) % 2;
      const int cube_y = (mpi_rank / 2) % 2;
      const int cube_x = mpi_rank % 2;
      if (has_ghosts)
      {
        k += cube_z*N/2;
        j += cube_y*N/2;
        i += cube_x*N/2;
      }
      else // Only 1 task
      {
        k += cube_z*N/2 - 1;
        j += cube_y*N/2 - 1;
        i += cube_x*N/2 - 1;
        if (k == -1)
          k = N - 1;
        else if (k == N)
          k = 0;
        if (j == -1)
          j = N - 1;
        else if (j == N)
          j = 0;
        if (i == -1)
          i = N - 1;
        else if (i == N)
          i = 0;
      }
      grid_coarse(i, j, k, Index) = recv_buffer(index);
    });
  }
  
  template<bool is_coloured = false>
  void persistent_faces(const int level)
  {
    const int ntasks = this->ntasks_at_level(level);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks == 1 || mpi_rank >= ntasks) return;
    
    auto grid = this->uniform_grids[level];
    const int N = grid.extent(0) - 2;
    const auto neighbouring_ranks_per_level = this->neighbouring_ranks_per_level[level];
    constexpr Kokkos::Array<int,6> rank_neighbour = {12, 14, 10, 16, 4, 22};
    std::vector<int> send_to_rank(6);
    for (int face = 0; face < 6; face++)
    {
      const int rank_face = neighbouring_ranks_per_level[rank_neighbour[face]];
      send_to_rank[face] = rank_face;
    }
    
    const int offset_level = this->get_offset_exchange(level);
    const int offset_send = 6*N*N + 12*N + 8;
    auto send_data = Kokkos::subview(this->buffer_data, std::make_pair(offset_level, offset_level + 6*N*N/(1+is_coloured)));
    auto recv_data = Kokkos::subview(this->buffer_data, std::make_pair(offset_level + offset_send, offset_level + offset_send + 6*N*N/(1+is_coloured)));
    for (int faces = 0; faces < 3; faces++)
    {
      if (ntasks == 8) // Left and right ranks are the same
      {
        const int rank_send = send_to_rank[2*faces];
        auto send_buffer = Kokkos::subview(send_data, std::make_pair(2*faces*N*N/(1+is_coloured), 2*(faces+1)*N*N/(1+is_coloured)));
        auto recv_buffer = Kokkos::subview(recv_data, std::make_pair(2*faces*N*N/(1+is_coloured), 2*(faces+1)*N*N/(1+is_coloured)));
        if constexpr (is_coloured)
          this->comm_coloured_faces[level].persistent_exchange(send_buffer, recv_buffer, rank_send);
        else
          this->comm_faces[level].persistent_exchange(send_buffer, recv_buffer, rank_send);
      }
      else
      {
        for (int side = 0; side < 2; side ++)
        {
          const int rank_send = send_to_rank[2*faces+side];
          auto send_buffer = Kokkos::subview(send_data, std::make_pair((2*faces+side)*N*N/(1+is_coloured), (2*faces+side+1)*N*N/(1+is_coloured)));
          auto recv_buffer = Kokkos::subview(recv_data, std::make_pair((2*faces+1-side)*N*N/(1+is_coloured), (2*faces+2-side)*N*N/(1+is_coloured)));
          if constexpr (is_coloured)
            this->comm_coloured_faces[level].persistent_exchange(send_buffer, recv_buffer, rank_send);
          else
            this->comm_faces[level].persistent_exchange(send_buffer, recv_buffer, rank_send);
        }
      }
    }
  }
  
  void persistent_edges_and_corners(const int level)
  {
    const int ntasks = this->ntasks_at_level(level);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks == 1 || mpi_rank >= ntasks) return;
    
    auto grid = this->uniform_grids[level];
    const int N = grid.extent(0) - 2;
    const auto neighbouring_ranks_per_level = this->neighbouring_ranks_per_level[level];
    constexpr Kokkos::Array<int,8> rank_neighbour_corners = {0, 2, 6, 8, 18, 20, 24, 26};
    constexpr Kokkos::Array<int,12> rank_neighbour_edges = {
      9, 11, 15, 17, // Fixed x and y
      3, 5, 21, 23,  // Fixed x and z
      1, 7, 19, 25   // Fixed y and z
    };
    std::vector<int> send_edges_to_rank(12);
    std::vector<int> send_corners_to_rank(8);
    for (int edge = 0; edge < 12; edge++)
    {
      const int rank_edge = neighbouring_ranks_per_level[rank_neighbour_edges[edge]];
      send_edges_to_rank[edge] = rank_edge;
    }
    for (int corner = 0; corner < 8; corner++)
    {
      const int rank_corner = neighbouring_ranks_per_level[rank_neighbour_corners[corner]];
      send_corners_to_rank[corner] = rank_corner;
    }
  
    const int offset_level = this->get_offset_exchange(level);
    const int offset_faces = 6*N*N;
    const int offset_send = 6*N*N + 12*N + 8;
    auto send_data = Kokkos::subview(this->buffer_data, std::make_pair(offset_level + offset_faces, offset_level + offset_faces + 12*N + 8));
    auto recv_data = Kokkos::subview(this->buffer_data, std::make_pair(offset_level + offset_send + offset_faces, offset_level + offset_send + offset_faces + 12*N + 8));
    for (int edge = 0; edge < 3; edge++)
    {
      if (ntasks == 8)
      {
        const int rank_send = send_edges_to_rank[edge*4];
        auto send_buffer = Kokkos::subview(send_data, std::make_pair(4*edge*N, 4*(edge+1)*N));
        auto recv_buffer = Kokkos::subview(recv_data, std::make_pair(4*edge*N, 4*(edge+1)*N));
        this->comm_edges_and_corners[level].persistent_exchange(send_buffer, recv_buffer, rank_send);
      }
      else
      {
        for (int side = 0; side < 4; side++)
        {
          const int rank_send = send_edges_to_rank[edge*4+side];
          auto send_buffer = Kokkos::subview(send_data, std::make_pair((4*edge+side)*N, (4*edge+side+1)*N));
          auto recv_buffer = Kokkos::subview(recv_data, std::make_pair((4*edge+ 3 - side)*N, (4*edge+4 - side)*N));
          this->comm_edges_and_corners[level].persistent_exchange(send_buffer, recv_buffer, rank_send);
        }
      }
    }
    if (ntasks == 8)
    {
      const int rank_send = send_corners_to_rank[0];
      auto send_buffer = Kokkos::subview(send_data, std::make_pair(12*N, 12*N + 8));
      auto recv_buffer = Kokkos::subview(recv_data, std::make_pair(12*N, 12*N + 8));
      this->comm_edges_and_corners[level].persistent_exchange(send_buffer, recv_buffer, rank_send);
    }
    else
    {
      for (int corner = 0; corner < 8; corner++)
      {
        const int rank_send = send_corners_to_rank[corner];
        auto send_buffer = Kokkos::subview(send_data, std::make_pair(12*N + corner, 12*N + corner + 1));
        auto recv_buffer = Kokkos::subview(recv_data, std::make_pair(12*N + 7 - corner, 12*N + 8 - corner));
        this->comm_edges_and_corners[level].persistent_exchange(send_buffer, recv_buffer, rank_send);
      }
    }
  }

  // Gather data by agglomerating ranks by a factor 8.
  // Examples: 512 -> 64, 64 -> 8, 8 -> 1
  void persistent_gather(const int level)
  {
    const int ntasks_fine = this->ntasks_at_level(level+1);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (mpi_rank >= ntasks_fine) return;

    const int ntasks = this->ntasks_at_level(level);
    auto grid = this->uniform_grids[level];
    const int has_ghost = (ntasks > 1);
    int N = grid.extent(0) / 2 - has_ghost;  
    const int offset_max = this->get_offset_exchange(this->get_level_max()+1);
    auto recv_data = Kokkos::subview(this->buffer_data, std::make_pair(offset_max, offset_max + 8*N*N*N));
    auto send_data = Kokkos::subview(this->buffer_data, std::make_pair(offset_max + 8*N*N*N, offset_max + 9*N*N*N));

    // Prepare recv buffers
    if (mpi_rank < ntasks)
    {
      for (int irank = 0; irank < 8; irank++)
      {
        const int rank = 8*mpi_rank + irank;
        auto recv_buffer = Kokkos::subview(recv_data, std::make_pair(irank*N*N*N, (irank+1)*N*N*N));
        this->comm_gather[level].irecv_persist(recv_buffer, rank, rank);
      }
    }
    this->comm_gather[level].isend_persist(send_data, mpi_rank/8, mpi_rank);
  }

  void persistent_scatter(const int level)
  {
    const int ntasks_fine = this->ntasks_at_level(level+1);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (mpi_rank >= ntasks_fine) return;

    // Scatter data from 1 rank into 8, accounting for ghosts, therefore needs overlap.
    const int ntasks = this->ntasks_at_level(level);
    const int has_ghosts = (ntasks > 1);
    const auto grid_coarse = this->uniform_grids[level];
    const int N = grid_coarse.extent(0) - 2*has_ghosts;
    const int M = N/2 + 2; // Size to send to each rank
    const int offset_max = this->get_offset_exchange(this->get_level_max()+1);
    auto recv_buffer = Kokkos::subview(this->buffer_data, std::make_pair(offset_max + 8*M*M*M, offset_max + 9*M*M*M));
    this->comm_scatter[level].irecv_persist(recv_buffer, mpi_rank/8, mpi_rank);

    if (mpi_rank >= ntasks) return;

    auto send_buffer = Kokkos::subview(this->buffer_data, std::make_pair(offset_max, offset_max + 8*M*M*M));
    for (int irank = 0; irank < 8; irank++)
    {
      const int rank = 8*mpi_rank+ irank;
      auto send_data = Kokkos::subview(send_buffer, std::make_pair(irank*M*M*M, (irank+1)*M*M*M));
      this->comm_scatter[level].isend_persist(send_data, rank, rank);
    }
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
    DYABLO_ASSERT_HOST_RELEASE( level_max >= this->level_min, "Cell level must be at least level_min to enter a V cycle" );
    constexpr bool mask_filter = (kernel_mode == KernelMode::MASKED_UNIFORM);
    const auto ntasks = this->ntasks_per_level;
    constexpr bool zero_initialise = true;
    constexpr bool is_black = false;

    // Fine to coarse sweep
    for (level_t level = level_max; level > level_min; level--)
    {
      smoothing<kernel_mode, zero_initialise>(level, Npre);
      pack_faces<Sol>(level);
      residual<kernel_mode>(level);

      if (ntasks[level] > ntasks[level - 1])
      {
        restriction<mask_filter, Rhs, Res, true>(level - 1);
        gather<Rhs, Rhs>(level - 1);
      }
      else
        restriction<mask_filter, Rhs, Res, false>(level - 1);
    } 

    // Compute coarsest solve
    smoothing<kernel_mode, zero_initialise>(level_min, Npre);

    // Coarse to fine sweep
    for (level_t level = level_min + 1; level <= level_max; level++)
    {
      if (ntasks[level] > ntasks[level - 1])
      {
        scatter<Sol>(level-1);
        prolongation<mask_filter, true>(level);
      }
      else
        prolongation<mask_filter, false>(level);

      pack_faces<Sol, is_black>(level);
      smoothing<kernel_mode>(level, Npost);
    }
  };

  Kokkos::Array<bool,3> getPeriodic() const
  {
    return this->periodic;
  }
  Kokkos::Array<int,3> getBoundary(const int level) const
  {
    return this->boundary[level];
  }

  int ntasks_at_level(int level) const
  {
    return this->ntasks_per_level[level];
  }

  UniformView_t at_level(level_t level) const
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level lower than level_min");
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level higher than level_max");
    return this->uniform_grids[level];
  }

  Kokkos::View<int*> get_buffer_indices(const uint32_t count) const
  {
    DYABLO_ASSERT_KOKKOS_DEBUG(count <= this->recv_indices.size(), "Cannot require more than grid size");
    return Kokkos::subview(this->recv_indices, std::make_pair(0u, count));
  }
  
  Kokkos::View<real_u_t*> get_buffer_data(const uint32_t count) const
  {
    DYABLO_ASSERT_KOKKOS_DEBUG(count <= this->buffer_data.size(), "Cannot require more than grid size");
    return Kokkos::subview(this->buffer_data, std::make_pair(0u, count));
  }

  template <typename Function>
  void reduce_cell(const std::string& kernel_name, const int level, const Function& f, real_u_t& result) const
  {
    const int ntasks = this->ntasks_at_level(level);
    if (ntasks == 1)
      reduce_cell<false>(kernel_name, level, f, result);
    else
      reduce_cell<true>(kernel_name, level, f, result);
  }

  template <typename Function>
  void foreach_cell(const std::string& kernel_name, const int level, const Function& f) const
  {
    const int ntasks = this->ntasks_at_level(level);
    if (ntasks == 1)
      foreach_cell<false>(kernel_name, level, f);
    else
      foreach_cell<true>(kernel_name, level, f);
  }

  template <typename Function>
  void foreach_cell_interior(const std::string& kernel_name, const int level, const Function& f) const
  {
    const int ntasks = this->ntasks_at_level(level);
    if (ntasks == 1)
      foreach_cell_interior<false>(kernel_name, level, f);
    else
      foreach_cell_interior<true>(kernel_name, level, f);
  }
  template <typename Function>
  void reduce_cell_interior(const std::string& kernel_name, const int level, const Function& f, real_u_t& result) const
  {
    const int ntasks = this->ntasks_at_level(level);
    if (ntasks == 1)
      reduce_cell_interior<false>(kernel_name, level, f, result);
    else
      reduce_cell_interior<true>(kernel_name, level, f, result);
  }

  template <typename Function>
  void foreach_cell_exterior(const std::string& kernel_name, const int level, const Function& f) const
  {
    const int ntasks = this->ntasks_at_level(level);
    if (ntasks == 1)
      foreach_cell_exterior<false>(kernel_name, level, f);
    else
      foreach_cell_exterior<true>(kernel_name, level, f);
  }
  template <typename Function, typename... Reducer_t>
  void reduce_cell_exterior(const std::string& kernel_name, const int level, const Function& f, real_u_t& result) const
  {
    const int ntasks = this->ntasks_at_level(level);
    if (ntasks == 1)
      reduce_cell_exterior<false>(kernel_name, level, f, result);
    else
      reduce_cell_exterior<true>(kernel_name, level, f, result);
  }

  template <int Index, bool faces_only, typename Function>
  void foreach_cell_exchange(const std::string& kernel_name, const int level, const Function& f)
  {
    const int ntasks = this->ntasks_at_level(level);
    if (ntasks == 1) 
      foreach_cell(kernel_name, level, f);
    else
    {
      Kokkos::fence();
      foreach_cell_interior(kernel_name, level, f);  
      if constexpr (faces_only)
      {
        exchange_faces(level);
        unpack_faces<Index>(level);
      }
      else
      {
        exchange_all(level);
        unpack_all<Index>(level);
      }
      foreach_cell_exterior(kernel_name, level, f);
    }
  }
  template <int Index, bool faces_only = true, typename Function>
  void reduce_cell_exchange(const std::string& kernel_name, const int level, const Function& f, real_u_t& result)
  {
    const int ntasks = this->ntasks_at_level(level);
    if (ntasks == 1) 
      reduce_cell(kernel_name, level, f, result);
    else
    {
      real_u_t result_interior(0), result_exterior(0);
      Kokkos::fence();
      reduce_cell_interior(kernel_name, level, f, result_interior);  
      if constexpr (faces_only)
      {
        exchange_faces(level);
        unpack_faces<Index>(level);
      }
      else
      {
        exchange_all(level);
        unpack_all<Index>(level);
      }
      reduce_cell_exterior(kernel_name, level, f, result_exterior);
      result = result_interior + result_exterior;
    }
  }

  template <bool is_red, bool zero_initialise = false, int Index, typename Function>
  void foreach_gauss_seidel_exchange(const std::string& kernel_name, const int level, const Function& f)
  {
    constexpr bool coloured_face = true;
    constexpr bool is_black = !is_red;
    const int ntasks = this->ntasks_at_level(level);
    if (ntasks == 1 || (zero_initialise && is_red)) 
      foreach_gauss_seidel<is_red>(kernel_name, level, f);
    else
    {
      Kokkos::fence();
      foreach_gauss_seidel_interior<is_red>(kernel_name, level, f);
      exchange_faces<coloured_face>(level);
      unpack_faces<Index, is_black>(level);
      foreach_gauss_seidel_exterior<is_red>(kernel_name, level, f);
    }
  }

  template <bool is_red, typename Function>
  void foreach_gauss_seidel(const std::string& kernel_name, const int level, const Function& f) const
  {
    const int ntasks = this->ntasks_at_level(level);
    if (ntasks == 1)
      foreach_gauss_seidel<is_red, false>(kernel_name, level, f);
    else
      foreach_gauss_seidel<is_red, true>(kernel_name, level, f);
  }

  template <bool is_red, typename Function>
  void foreach_gauss_seidel_interior(const std::string& kernel_name, const int level, const Function& f) const
  {
    const int ntasks = this->ntasks_at_level(level);
    if (ntasks == 1)
      foreach_gauss_seidel_interior<is_red, false>(kernel_name, level, f);
    else
      foreach_gauss_seidel_interior<is_red, true>(kernel_name, level, f);
  }

  template <bool is_red, typename Function>
  void foreach_gauss_seidel_exterior(const std::string& kernel_name, const int level, const Function& f) const
  {
    const int ntasks = this->ntasks_at_level(level);
    if (ntasks == 1)
      foreach_gauss_seidel_exterior<is_red, false>(kernel_name, level, f);
    else
      foreach_gauss_seidel_exterior<is_red, true>(kernel_name, level, f);
  }

  template <bool has_ghosts, typename Function>
  void reduce_cell(const std::string& kernel_name, const int level, const Function& f, real_u_t& result) const
  {
    const size_t N = this->uniform_grids[level].extent(0) - 2*has_ghosts;
    Kokkos::parallel_reduce( kernel_name, Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N, N, N}),
      KOKKOS_LAMBDA( const size_t i, const size_t j, const size_t k, real_u_t& update )
    {
      f( i + has_ghosts, j + has_ghosts, k + has_ghosts, update );
    }, Kokkos::Sum<real_u_t>(result));
  }

  template <bool has_ghosts, typename Function>
  void foreach_cell(const std::string& kernel_name, const int level, const Function& f) const
  {
    const size_t N = this->uniform_grids[level].extent(0) - 2*has_ghosts;
    Kokkos::parallel_for(kernel_name, Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {N, N, N}),
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      f( i + has_ghosts, j + has_ghosts, k + has_ghosts );
    });
  }

  template <bool has_ghosts, typename Function>
  void foreach_cell_interior(const std::string& kernel_name, const int level, const Function& f) const
  {
    const size_t N = this->uniform_grids[level].extent(0) - 2*has_ghosts;
    const size_t M = N - 2; // size of update region
    Kokkos::parallel_for(kernel_name, Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {M, M, M}),
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      f( i + 1 + has_ghosts, j + 1 + has_ghosts, k + 1 + has_ghosts );
    });
  }
  template <bool has_ghosts, typename Function>
  void reduce_cell_interior(const std::string& kernel_name, const int level, const Function& f, real_u_t& result) const
  {
    const size_t N = this->uniform_grids[level].extent(0) - 2*has_ghosts;
    const size_t M = N - 2; // size of update region
    Kokkos::parallel_reduce( kernel_name, Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {M, M, M}),
      KOKKOS_LAMBDA( const size_t i, const size_t j, const size_t k, real_u_t& update )
    {
      f( i + 1 + has_ghosts, j + 1 + has_ghosts, k + 1 + has_ghosts, update );
    }, Kokkos::Sum<real_u_t>(result));
  }

  template <bool has_ghosts, typename Function>
  void foreach_cell_exterior(const std::string& kernel_name, const int level, const Function& f) const
  {
    const size_t N = this->uniform_grids[level].extent(0) - 2*has_ghosts;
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

  template <bool has_ghosts, typename Function>
  void reduce_cell_exterior(const std::string& kernel_name, const int level, const Function& f, real_u_t& result) const
  {
    const size_t N = this->uniform_grids[level].extent(0) - 2*has_ghosts;
    const int M = N - 2; // size of interior region
    const int n_xfaces = 2*M*M;
    const int n_yfaces = 2*N*M;
    const int n_zfaces = 2*N*N;
    const int n_tot = n_xfaces + n_yfaces + n_zfaces;
    Kokkos::parallel_reduce(kernel_name, n_tot,
      KOKKOS_LAMBDA(int index, real_u_t& update)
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
      f( i + has_ghosts, j + has_ghosts, k + has_ghosts, update );
    }, Kokkos::Sum<real_u_t>(result));
  }

  template <bool is_red, bool has_ghosts, typename Function>
  void foreach_gauss_seidel(const std::string& kernel_name, const int level, const Function& f) const
  {
    const int N = this->uniform_grids[level].extent(0) - 2*has_ghosts;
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
    const int N = this->uniform_grids[level].extent(0) - 2*has_ghosts;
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
    const size_t N = this->uniform_grids[level].extent(0) - 2*has_ghosts;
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

  template <KernelMode kernel_mode, bool zero_initialise = false>
  void smoothing(const level_t level, const uint32_t Niter)
  {
    DYABLO_ASSERT_HOST_DEBUG( Niter > 0, "Need a positive number of iterations" );
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level lower than level_min");
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level higher than level_max");
    const int ntasks = this->ntasks_at_level(level);
    const int ntasks_finest = this->ntasks_at_level(this->level_max);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks_finest > 1 && mpi_rank >= ntasks) return;
    DYABLO_ASSERT_HOST_DEBUG( Niter != 0, "Niter should not be equal to zero" );  
    constexpr bool is_black = false;
    for (uint32_t iter = 0; iter < Niter; iter++)
    {
      if (zero_initialise && iter == 0)
        gauss_seidel<kernel_mode, true>(level);
      else
        gauss_seidel<kernel_mode>(level);
      if (iter < (Niter - 1)) pack_faces<Sol, is_black>(level);
    }
  }

  real_u_t truncation_and_norm(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level lower than level_min");
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level higher than level_max");
    const auto grid = this->uniform_grids[level];
    real_u_t trunc_sqr(0);
    const size_t N = 1 << level;
    const real_u_t size_x = (this->xmax-this->xmin)/N; 
    const real_u_t size_y = (this->ymax-this->ymin)/N; 
    const real_u_t size_z = (this->zmax-this->zmin)/N; 
    constexpr real_u_t one = 1;
    const Kokkos::Array<real_u_t, 3> invsize2 = {one/(size_x * size_x), one/(size_y * size_y), one/(size_z * size_z)};
    const Kokkos::Array<int, 3> boundary = this->getBoundary(level);
    const Kokkos::Array<bool, 3> periodic = this->getPeriodic();
    const int ncells_1d = grid.extent(0);
    constexpr bool communicate_faces = true;
    reduce_cell_exchange<Sol, communicate_faces>("Truncation and norm", level,
      KOKKOS_LAMBDA(const int i, const int j, const int k, real_u_t & update_trunc_sqr)
    { 
      const real_u_t phi_C = grid(i, j, k, Sol);
      const real_u_t rhs = grid(i, j, k, Rhs);
      const real_u_t op = operator_kernel<KernelMode::UNIFORM>(grid, {i, j, k}, phi_C, ncells_1d, invsize2, boundary, periodic);
      const real_u_t tmp = rhs - op;
      update_trunc_sqr += tmp * tmp;
    }, trunc_sqr);

    const int ntasks = this->ntasks_at_level(level);
    if (ntasks != 1)
      this->mpi_comm.MPI_Allreduce( &trunc_sqr, &trunc_sqr, 1, MpiComm::MPI_Op_t::SUM );

    return Kokkos::sqrt(trunc_sqr);
  }

  template <KernelMode kernel_mode>
  void operator_stencil(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level lower than level_min");
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level higher than level_max");
    auto grid = this->uniform_grids[level];
    const size_t N = 1 << level;
    const real_u_t size_x = (this->xmax-this->xmin)/N; 
    const real_u_t size_y = (this->ymax-this->ymin)/N; 
    const real_u_t size_z = (this->zmax-this->zmin)/N; 
    constexpr real_u_t one = 1;
    const Kokkos::Array<real_u_t, 3> invsize2 = {one/(size_x * size_x), one/(size_y * size_y), one/(size_z * size_z)};
    const Kokkos::Array<int, 3> boundary = this->getBoundary(level);
    const Kokkos::Array<bool, 3> periodic = this->getPeriodic();
    const int ncells_1d = grid.extent(0);
    constexpr bool communicate_faces = true;
    foreach_cell_exchange<Sol, communicate_faces>("Operator stencil", level,
      KOKKOS_LAMBDA(const int i, const int j, const int k)
    { 
      const real_u_t phi_C = grid(i, j, k, Sol);
      real_u_t& res = grid(i, j, k, Res);
      res = operator_kernel<kernel_mode>(grid, {i, j, k}, phi_C, ncells_1d, invsize2, boundary, periodic);
    });
  }

  template <KernelMode kernel_mode>
  void residual(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level lower than level_min");
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level higher than level_max");
    const int ntasks = this->ntasks_at_level(level);
    const int ntasks_finest = this->ntasks_at_level(this->level_max);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks_finest > 1 && mpi_rank >= ntasks) return;

    auto grid = this->uniform_grids[level];
    const size_t N = 1 << level;
    const real_u_t size_x = (this->xmax-this->xmin)/N; 
    const real_u_t size_y = (this->ymax-this->ymin)/N; 
    const real_u_t size_z = (this->zmax-this->zmin)/N; 
    constexpr real_u_t one = 1;
    const Kokkos::Array<real_u_t, 3> invsize2 = {one/(size_x * size_x), one/(size_y * size_y), one/(size_z * size_z)};
    const Kokkos::Array<int, 3> boundary = this->boundary[level];
    const Kokkos::Array<bool, 3> periodic = this->periodic;
    const int ncells_1d = grid.extent(0);
    constexpr bool communicate_faces = true;
    foreach_cell_exchange<Sol, communicate_faces>("Residual", level,
      KOKKOS_LAMBDA(const int i, const int j, const int k)
    { 
      residual_kernel<kernel_mode>(grid, {i, j, k}, ncells_1d, invsize2, boundary, periodic);
    });
  }

  template <KernelMode kernel_mode>
  KOKKOS_INLINE_FUNCTION
  static void residual_kernel(UniformView_t grid, const UniformIndices_t& indices, const size_t ncells_1d, const Kokkos::Array<real_u_t, 3>& invsize2, const Kokkos::Array<int, 3>& boundary, const Kokkos::Array<bool, 3>& periodic)
  {
    real_u_t mask(0);
    if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
    {
      mask = grid(indices[IX], indices[IY], indices[IZ], Mask);
      if (mask <= 0) return;
    }
    const real_u_t phi_C = grid(indices[IX], indices[IY], indices[IZ], Sol);
    real_u_t& res = grid(indices[IX], indices[IY], indices[IZ], Res);
    const real_u_t rhs = grid(indices[IX], indices[IY], indices[IZ], Rhs);
    const real_u_t operator_value = operator_kernel<kernel_mode>(grid, indices, phi_C, ncells_1d, invsize2, boundary, periodic, mask);
    res = rhs - operator_value;
  }

  real_u_t truncation_norm(const level_t level)
  {
    real_u_t truncation_sqr(0);
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level lower than level_min");
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level higher than level_max");
    const auto grid = this->uniform_grids[level];
    reduce_cell("Compute truncation norm", level,
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t k, real_u_t & update_truncation_sqr)
    { 
      const real_u_t truncation_tmp = grid(i, j, k, Rhs) - grid(i, j, k, Res);
      update_truncation_sqr += truncation_tmp * truncation_tmp;
    }, truncation_sqr);

    const int ntasks = this->ntasks_at_level(level);
    if (ntasks != 1)
      this->mpi_comm.MPI_Allreduce( &truncation_sqr, &truncation_sqr, 1, MpiComm::MPI_Op_t::SUM );

    return Kokkos::sqrt(truncation_sqr);
  }

  template<VarIndex_uniform var_index>
  real_u_t L2_norm(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level lower than level_min");
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level higher than level_max");
    real_u_t tmp_sqr(0);
    const auto grid = this->uniform_grids[level];
    reduce_cell("Compute Residual norm", level,
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t k, real_u_t & update_tmp_sqr)
    { 
      const real_u_t tmp = grid(i, j, k, var_index);
      update_tmp_sqr += tmp * tmp;
    }, tmp_sqr);

    const int ntasks = this->ntasks_at_level(level);
    if (ntasks != 1)
      this->mpi_comm.MPI_Allreduce( &tmp_sqr, &tmp_sqr, 1, MpiComm::MPI_Op_t::SUM );

    return Kokkos::sqrt(tmp_sqr);
  }

  template<bool mask_filter, VarIndex_uniform Iparent, VarIndex_uniform Ichildren, bool parent_gather = false, typename ViewCoarse, typename ViewFine>
  KOKKOS_INLINE_FUNCTION
  static void restriction_kernel(ViewCoarse grid_coarse, const ViewFine grid_fine, const int i, const int j, const int k)
  {
    constexpr real_u_t inv_ns = 1./8.;

    // Find children indices
    const int kk = 2*k;
    const int jj = 2*j;
    const int ii = 2*i;
    real_u_t result(0);
    for (int dk = 0; dk <= 1; dk++)
    for (int dj = 0; dj <= 1; dj++)
    for (int di = 0; di <= 1; di++)
    {
      const int ic = ii + di;
      const int jc = jj + dj;
      const int kc = kk + dk;

      if (masked_cell<mask_filter>(grid_fine, ic, jc, kc))
        continue;

      result += grid_fine(ic, jc, kc, Ichildren);
    }

    grid_coarse(i, j, k, Iparent) = result * inv_ns;
  }

  template<bool mask_filter, VarIndex_uniform Iparent, VarIndex_uniform Ichildren, bool parent_gather = false>
  void restriction(const level_t level)
  {
    const int ntasks = this->ntasks_at_level(level+1);
    const int ntasks_finest = this->ntasks_at_level(this->level_max);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks_finest > 1 && mpi_rank >= ntasks) return;

    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level lower than level_min");
    DYABLO_ASSERT_HOST_DEBUG( (level+1) <= level_max, "Requesting uniform grid fields at level higher than level_max");
    const int ntasks_fine = this->ntasks_at_level(level+1);
    const int ntasks_coarse = this->ntasks_at_level(level);
    const int has_ghosts_coarse = (ntasks_coarse > 1);
    const int has_ghosts_fine = (ntasks_fine > 1);
    const int Nf = this->uniform_grids[level+1].extent(0) - 2*has_ghosts_fine;
    const int Nc = Nf/2;
    int cube_x(0), cube_y(0), cube_z(0);
    if (ntasks_fine > ntasks_coarse)
    {
      cube_x = mpi_rank % 2;
      cube_y = (mpi_rank / 2) % 2;
      cube_z = (mpi_rank / 4) % 2;
    }
    auto grid_coarse = Kokkos::subview(this->uniform_grids[level], 
                std::make_pair(has_ghosts_coarse + Nc*cube_x, has_ghosts_coarse + Nc*(cube_x+1)), 
                std::make_pair(has_ghosts_coarse + Nc*cube_y, has_ghosts_coarse + Nc*(cube_y+1)), 
                std::make_pair(has_ghosts_coarse + Nc*cube_z, has_ghosts_coarse + Nc*(cube_z+1)), 
                Kokkos::ALL()); 
    auto grid_fine = Kokkos::subview(this->uniform_grids[level+1], 
                std::make_pair(has_ghosts_fine, Nf + has_ghosts_fine), 
                std::make_pair(has_ghosts_fine, Nf + has_ghosts_fine), 
                std::make_pair(has_ghosts_fine, Nf + has_ghosts_fine), 
                Kokkos::ALL()); 
    Kokkos::parallel_for("Restriction", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {Nc, Nc, Nc}),
      KOKKOS_LAMBDA(const size_t i, const size_t j, const size_t k)
    { 
      if (masked_cell<mask_filter, parent_gather>(grid_coarse, i, j, k))
        return;
      restriction_kernel<mask_filter, Iparent, Ichildren, parent_gather>(grid_coarse, grid_fine, i, j, k);
    });
  }

  template<bool mask_filter, bool parent_gather = false, typename Array_t>
  KOKKOS_INLINE_FUNCTION
  static real_u_t injection_kernel(const Array_t grid_coarse, const int i, const int j, const int k)
  {    
    const int ip = i / 2;
    const int jp = j / 2;
    const int kp = k / 2;
    if (masked_cell<mask_filter, parent_gather>(grid_coarse, ip, jp, kp))
      return 0;
    else
      return grid_coarse(ip, jp, kp, Sol);
  }

  template<bool mask_filter>
  KOKKOS_INLINE_FUNCTION
  static real_u_t prolongation_kernel(const UniformView_t grid, const int ncells_1d, const int has_ghosts, const int i, const int j, const int k)
  {
    const int shift_x = 2 * ((i-has_ghosts) % 2) - 1;
    const int shift_y = 2 * ((j-has_ghosts) % 2) - 1;
    const int shift_z = 2 * ((k-has_ghosts) % 2) - 1;

    int in = i + shift_x;
    int jn = j + shift_y;
    int kn = k + shift_z;
    if (!has_ghosts) // is periodic
    {
      in = (in == -1) ? ncells_1d - 1 : (in == ncells_1d) ? 0 : in;
      jn = (jn == -1) ? ncells_1d - 1 : (jn == ncells_1d) ? 0 : jn;
      kn = (kn == -1) ? ncells_1d - 1 : (kn == ncells_1d) ? 0 : kn;
    }

    real_u_t result(0), f(0);
    constexpr real_u_t three_quarters = 0.75;
    constexpr real_u_t half = 0.5;
    for( int dk=0; dk<2; dk++ )
    for( int dj=0; dj<2; dj++ )
    for( int di=0; di<2; di++ )
    {
      const int ii = (di == 0) ? i : in;
      const int jj = (dj == 0) ? j : jn;
      const int kk = (dk == 0) ? k : kn;
      if (masked_cell<mask_filter>(grid, ii, jj, kk))
        continue;
      
      f = (three_quarters - half*di)*(three_quarters - half*dj)*(three_quarters - half*dk);
      result += f * grid(ii, jj, kk, Res);
    }
    return result;
  };

  template<bool mask_filter, bool parent_gather = false>
  void prolongation(const level_t level)
  {
    const int ntasks_fine = this->ntasks_at_level(level);
    const int ntasks_finest = this->ntasks_at_level(this->level_max);
    const int mpi_rank = this->mpi_comm.MPI_Comm_rank();
    if (ntasks_finest > 1 && mpi_rank >= ntasks_fine) return;

    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level lower than level_min");
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level higher than level_max");    
    auto grid_fine = this->uniform_grids[level];
    const int ntasks_coarse = this->ntasks_at_level(level-1);
    const int has_ghosts_coarse = (ntasks_coarse > 1);
    const int has_ghosts_fine = (ntasks_fine > 1);
    const int Nf = grid_fine.extent(0) - 2*has_ghosts_fine;
    const int Nc = Nf/2;
    int cube_x(0), cube_y(0), cube_z(0);
    if (ntasks_fine > ntasks_coarse)
    {
      cube_x = mpi_rank % 2;
      cube_y = (mpi_rank / 2) % 2;
      cube_z = (mpi_rank / 4) % 2;
    }
    auto sub_grid_coarse = Kokkos::subview(this->uniform_grids[level-1], 
                std::make_pair(has_ghosts_coarse + Nc*cube_x, has_ghosts_coarse + Nc*(cube_x+1)), 
                std::make_pair(has_ghosts_coarse + Nc*cube_y, has_ghosts_coarse + Nc*(cube_y+1)), 
                std::make_pair(has_ghosts_coarse + Nc*cube_z, has_ghosts_coarse + Nc*(cube_z+1)), 
                Kokkos::ALL()); 
    auto sub_grid_fine = Kokkos::subview(grid_fine, 
                std::make_pair(has_ghosts_fine, Nf + has_ghosts_fine), 
                std::make_pair(has_ghosts_fine, Nf + has_ghosts_fine), 
                std::make_pair(has_ghosts_fine, Nf + has_ghosts_fine), 
                Kokkos::ALL()); 
    Kokkos::parallel_for("Injection", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {Nf, Nf, Nf}),
      KOKKOS_LAMBDA(const int i, const int j, const int k)
    { 
      if (masked_cell<mask_filter>(sub_grid_fine, i, j, k))
        return;
      const real_u_t result = injection_kernel<mask_filter, parent_gather>(sub_grid_coarse, i, j, k);
      sub_grid_fine(i, j, k, Res) = result;
    });
    pack_all<Res>(level);
    constexpr bool communicate_all = false;
    foreach_cell_exchange<Res, communicate_all>("Prolongation Unigrid", level,  
      KOKKOS_LAMBDA(const int i, const int j, const int k)
    { 
      if (masked_cell<mask_filter>(grid_fine, i, j, k))
        return;
      const real_u_t result = prolongation_kernel<mask_filter>(grid_fine, Nf, has_ghosts_fine, i, j, k);
      grid_fine(i, j, k, Sol) += result;
    });
  }

  template<KernelMode kernel_mode, bool zero_initialise = false, bool is_red>
  void gauss_seidel_colour(const level_t level)
  {
    DYABLO_ASSERT_HOST_DEBUG( level >= level_min, "Requesting uniform grid fields at level lower than level_min");
    DYABLO_ASSERT_HOST_DEBUG( level <= level_max, "Requesting uniform grid fields at level higher than level_max");
    auto grid = this->uniform_grids[level];
    const size_t N = 1 << level;
    const real_u_t size_x = (this->xmax-this->xmin)/N; 
    const real_u_t size_y = (this->ymax-this->ymin)/N; 
    const real_u_t size_z = (this->zmax-this->zmin)/N; 
    constexpr real_u_t one = 1;
    const Kokkos::Array<real_u_t, 3> invsize2 = {one/(size_x * size_x), one/(size_y * size_y), one/(size_z * size_z)};
    const Kokkos::Array<int, 3> boundary = this->boundary[level];
    const Kokkos::Array<bool, 3> periodic = this->periodic;
    const int ncells_1d = grid.extent(0);
    constexpr int initialiser =   (zero_initialise && is_red) ? 1 
                                : (zero_initialise && !is_red) ? 0
                                : -1;

    foreach_gauss_seidel_exchange<is_red, zero_initialise, Sol>("Gauss-Seidel", level,
      KOKKOS_LAMBDA(const int i, const int j, const int k)
    { 
      relax_kernel<kernel_mode, initialiser>(grid, {i,j,k}, ncells_1d, invsize2, boundary, periodic);
    });
  };

  int get_offset_exchange(const int level) const 
  { 
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "get_offset_exchange should not be called for single rank");
    return this->offset_level_exchange[level]; 
  };
  level_t get_level_max() const { return this->level_max; };

  template<Target target, typename Shape_t>
  void update_amr_to_unigrid_indices(ForeachCell& foreach_cell, IterationSpace_levels& iterationspace_levels, const Shape_t& shape)
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "get_offset_exchange should not be called for single rank");
    const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
    const level_t level_coarse = foreach_cell.get_amr_mesh().get_level_min();
    const level_t level_grid_max = this->get_level_max();
    auto grid = this->at_level(level_grid_max);
    constexpr bool leaves_local = has_leaves_local<target>();
    constexpr bool without_leaves_ghost = false;
    constexpr bool with_intermediates_local = true;
    constexpr bool without_intermediates_ghost = false;

    const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level_coarse, shape);
    // Count number of cells to send
    const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm(); 
    const uint32_t b = iter_space_level.bx() / 2;
    const uint32_t nbCellsPerBlock = b*b*b;
    const int nbOcts = iter_space_level.iOct_count();

    const int ntasks = this->ntasks_at_level(level_grid_max);
    const int ntasks_1d = std::cbrt(ntasks);
    const int level_ntasks = std::log2(ntasks) / 3;
    const int diff_level = level_coarse - level_ntasks;
    // Count octs per rank
    std::vector<int> send_sizes( mpi_size ), recv_sizes( mpi_size );
    Kokkos::View<int*> send_sizes_d( "send_sizes", ntasks );
    Kokkos::View<int*> send_octs( "send_octs", nbOcts );
    Kokkos::deep_copy(send_sizes_d, 0);
    Kokkos::parallel_for("Count number of octs per coarse ranks", nbOcts,
      KOKKOS_LAMBDA (const int i)
    {
      const auto iOct = iter_space_level.getOct(i);
      auto lc = lmesh.get_logical_coords(iOct);
      const int ix = lc[IX] >> diff_level;
      const int iy = lc[IY] >> diff_level;
      const int iz = lc[IZ] >> diff_level;
      const int irank = compute_morton_key(ix, iy, iz);
      Kokkos::atomic_inc(&send_sizes_d(irank)); 
    });
    auto send_sizes_h = Kokkos::create_mirror_view(send_sizes_d);
    Kokkos::deep_copy(send_sizes_h, send_sizes_d);
    int offset(0);
    for (int itask = 0; itask < ntasks; itask++)
    {
      send_sizes[itask] = send_sizes_h[itask] * nbCellsPerBlock;
      if (send_sizes[itask] == 0) continue;

      Kokkos::parallel_scan("Fill send buffer octs", nbOcts,
        KOKKOS_LAMBDA (const int i, int& count, bool final)
      {
        const auto iOct = iter_space_level.getOct(i);
        auto lc = lmesh.get_logical_coords(iOct);
        const int ix = lc[IX] >> diff_level;
        const int iy = lc[IY] >> diff_level;
        const int iz = lc[IZ] >> diff_level;
        const int irank = compute_morton_key(ix, iy, iz);
        if (irank != itask) return;
        if (final)
          send_octs(offset + count) = i; 
        count++;
      });
      offset += send_sizes_h[itask];
    }
    this->send_octs = send_octs;
    mpi_comm.MPI_Alltoall(  send_sizes.data(), 1, 
                            recv_sizes.data(), 1);  
      
    const int total_recv_count = std::accumulate( recv_sizes.begin(), 
                                                  recv_sizes.end(), 0 );
    this->set_recv_sizes(recv_sizes);
    this->set_send_sizes(send_sizes);
    const int total_send_count = nbOcts * nbCellsPerBlock;
    auto send_indices = Kokkos::subview(this->send_indices, std::make_pair(0, total_send_count));
    auto recv_indices = this->get_buffer_indices(total_recv_count);
    const int ncells_1d_tot = 1 << level_grid_max;
    const int ncells_1d = ncells_1d_tot / ntasks_1d;

    Kokkos::parallel_for("Unigrid indices", total_send_count, 
      KOKKOS_LAMBDA( const uint32_t index)
    {
      uint32_t iOct_raw = index/nbCellsPerBlock;
      uint32_t idx = index%nbCellsPerBlock;
      uint32_t k = idx/(b*b);
      uint32_t j = (idx - k*b*b)/b;
      uint32_t i = idx - j*b - k*b*b;
      uint32_t iOct_i = send_octs(iOct_raw);
      auto iOct = iter_space_level.getOct(iOct_i);
      auto lc = lmesh.get_logical_coords(iOct);
      const int ix = (b*lc[IX] + i) % ncells_1d;
      const int iy = (b*lc[IY] + j) % ncells_1d;  
      const int iz = (b*lc[IZ] + k) % ncells_1d;
      send_indices(index) = ix + ncells_1d*(iy + ncells_1d*iz);
    });
    MPI_exchange<int> exchange_int(mpi_comm);
    Kokkos::fence();
    exchange_int.begin_exchange(send_indices, send_sizes, recv_indices, recv_sizes);
    exchange_int.waitall();
    
    // Persistent coarse <-> unigrid comms
    this->comm_unigrid_to_coarse.clear();
    this->comm_coarse_to_unigrid.clear();
    std::vector<int> send_sizes_offsets(mpi_size+1), recv_sizes_offsets(mpi_size+1);
    std::exclusive_scan(send_sizes.begin(), send_sizes.end(), send_sizes_offsets.begin(), 0);
    std::exclusive_scan(recv_sizes.begin(), recv_sizes.end(), recv_sizes_offsets.begin(), 0);
    send_sizes_offsets.back() = send_sizes_offsets[mpi_size - 1] + send_sizes.back();
    recv_sizes_offsets.back() = recv_sizes_offsets[mpi_size - 1] + recv_sizes.back();

    auto unigrid_data = this->get_buffer_data(total_recv_count);
    auto coarse_data = this->get_data_send_from_amr();
    this->comm_unigrid_to_coarse.irecv_persist(coarse_data, send_sizes_offsets);
    this->comm_coarse_to_unigrid.isend_persist(coarse_data, send_sizes_offsets);
    const int mpi_rank = mpi_comm.MPI_Comm_rank();
    if (mpi_rank < ntasks)
    {
      this->comm_unigrid_to_coarse.isend_persist(unigrid_data, recv_sizes_offsets);
      this->comm_coarse_to_unigrid.irecv_persist(unigrid_data, recv_sizes_offsets);
    }
  }


  template<int N = 1>
  Kokkos::View<real_u_t*> get_data_send_from_amr() 
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "get_data_send_from_amr should not be called for single rank");
    auto sizes = this->send_sizes;
    const int count = std::accumulate( sizes.begin(), sizes.end(), 0 );
    auto subview = Kokkos::subview(this->send_data, std::make_pair(0, count*N));
    return subview;
  };
  Kokkos::View<int*> get_indices_recv_from_amr() 
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "get_indices_recv_from_amr should not be called for single rank");
    auto sizes = this->recv_sizes;
    const int count = std::accumulate( sizes.begin(), sizes.end(), 0 );
    auto subview = Kokkos::subview(this->recv_indices, std::make_pair(0, count));
    return subview;
  };
  void set_send_sizes(const std::vector<int>& sizes) 
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "set_send_sizes should not be called for single rank");
    this->send_sizes = sizes;
  };
  void set_recv_sizes(const std::vector<int>& sizes) 
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "set_recv_sizes should not be called for single rank");
    this->recv_sizes = sizes;
  };
  std::vector<int>& get_send_sizes() 
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "get_send_sizes should not be called for single rank");
    return this->send_sizes;
  };
  std::vector<int>& get_recv_sizes() 
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "get_recv_sizes should not be called for single rank");
    return this->recv_sizes;
  };
  Kokkos::View<int*> get_send_octs() 
  {
    const int mpi_size = this->mpi_comm.MPI_Comm_size();
    DYABLO_ASSERT_HOST_RELEASE(mpi_size > 1, "get_send_octs should not be called for single rank");
    return this->send_octs;
  };
private:
  std::vector<UniformView_t> uniform_grids;
  std::vector<int> ntasks_per_level;
  Kokkos::Array<bool,3> periodic;
  std::vector<Kokkos::Array<int,3>> boundary;
  real_u_t xmin, xmax, ymin, ymax, zmin, zmax;
  level_t level_nompi;
  MpiComm mpi_comm;
  level_t level_max; // Max cell level
  // MPI
  MPI_exchange<real_u_t> comm_coarse_to_unigrid, comm_unigrid_to_coarse;
  std::vector<MPI_exchange<real_u_t>> comm_faces, comm_coloured_faces, comm_edges_and_corners;
  std::vector<MPI_exchange<real_u_t>> comm_gather, comm_scatter;
  std::vector<int> offset_level_exchange;
  std::vector<std::array<int,27>> neighbouring_ranks_per_level; // Neighbour ranks
  std::vector<int> recv_sizes, send_sizes; // Size offsets for ranks of cells in Ugrid at level_max
  Kokkos::View<int*> recv_indices, send_indices;
  Kokkos::View<int*> send_octs; // Used for coarse to distributed Unigrid to keep track of which octs are sent
  Kokkos::View<real_u_t*> buffer_data, send_data;
  // TODO: Find a way to connect the stencils to the theory implementation 
  // without having to rewrite them for each implementation. 
  // Maybe by having a stencil provider in the theory implementation that can be called in the kernels?
  KOKKOS_INLINE_FUNCTION 
  static constexpr Kokkos::Array<real_u_t,3> uniform_stencil_coeff()
  {
    return Kokkos::Array<real_u_t,3>{1.0, -2.0, 1.0};
  };
  template <bool isNonPeriodicOnLeft>
  KOKKOS_INLINE_FUNCTION
  static constexpr Kokkos::Array<real_u_t,3> nonuniform_stencil_coeff()
  {
    return isNonPeriodicOnLeft ?  Kokkos::Array<real_u_t,3>{8.0/3.0, -4.0, 4.0/3.0}
                                : Kokkos::Array<real_u_t,3>{4.0/3.0, -4.0, 8.0/3.0};  // Is Dirichlet on right
  };
  KOKKOS_INLINE_FUNCTION
  static const Kokkos::Array<real_u_t,3> asymmetric_stencil_coeff(const real_u_t& a, const real_u_t& b)
  {
    constexpr real_u_t two = 2.0;
    return Kokkos::Array<real_u_t,3>{ two / (a * (a + b)), 
                                     -two / (a * b),
                                      two / (b * (a + b))};
  };

  template<ComponentIndex3D dir, int side, VarIndex_uniform var>
  KOKKOS_INLINE_FUNCTION
  static real_u_t get_value(const UniformView_t grid, const UniformIndices_t& indices)
  {
    static_assert(dir <= IZ, "dir should be IX, IY or IZ");
    static_assert(abs(side) == 1, "Side should be -1 or 1");

    if constexpr (dir == IX)
      return grid(indices[IX] + side, indices[IY], indices[IZ], var);
    if constexpr (dir == IY)
      return grid(indices[IX], indices[IY] + side, indices[IZ], var);
    else // dir == IZ
      return grid(indices[IX], indices[IY], indices[IZ] + side, var);
  }

  template<ComponentIndex3D dir, int side, VarIndex_uniform var>
  KOKKOS_INLINE_FUNCTION
  static real_u_t get_value_periodic(const UniformView_t grid, const UniformIndices_t& indices, const int ncells_1d)
  {
    static_assert(dir <= IZ, "dir should be IX, IY or IZ");
    static_assert(abs(side) == 1, "Side should be -1 or 1");

    int index(0);
    if constexpr (side == -1)
      index = (indices[dir] == 0) ? ncells_1d - 1 : indices[dir] - 1;
    else // side == 1
      index = (indices[dir] == ncells_1d - 1) ? 0 : indices[dir] + 1;

    if constexpr (dir == IX)
      return grid(index, indices[IY], indices[IZ], var);
    else if constexpr (dir == IY)
      return grid(indices[IX], index, indices[IZ], var);
    else // dir == IZ
      return grid(indices[IX], indices[IY], index, var);
  }

  template<ComponentIndex3D dir, bool zero_neighbors = false>
  KOKKOS_INLINE_FUNCTION
  static void stencil_kernel_uniform(const UniformView_t grid, const UniformIndices_t& indices, const int ncells_1d, 
      real_u_t& phi_L, real_u_t& phi_R, real_u_t& f_L, real_u_t& f_C, real_u_t& f_R, const int boundary, const bool is_periodic)
  {
    if (boundary == Boundary::UNIGRID)
    {
      if (!is_periodic && indices[dir] == 0)
      {
        constexpr bool nonPeriodicLeft = true;
        const auto coeff = nonuniform_stencil_coeff<nonPeriodicLeft>();
        f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
        if constexpr (zero_neighbors) return;
        phi_L = 0;
        phi_R = get_value<dir, 1, Sol>(grid, indices);
      }
      else if (!is_periodic && (indices[dir] == (ncells_1d-1)))
      {
        constexpr bool nonPeriodicRight = false;
        const auto coeff = nonuniform_stencil_coeff<nonPeriodicRight>();
        f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
        if constexpr (zero_neighbors) return;
        phi_L = get_value<dir, -1, Sol>(grid, indices);
        phi_R = 0;  
      }
      else
      {
        const auto coeff = uniform_stencil_coeff();
        f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
        if constexpr (zero_neighbors) return;
        phi_L = get_value_periodic<dir, -1, Sol>(grid, indices, ncells_1d);
        phi_R = get_value_periodic<dir, 1, Sol>(grid, indices, ncells_1d); 
      }
    }
    else // Distributed Unigrid
    {
      if (is_periodic)
      {
        const auto coeff = uniform_stencil_coeff();
        f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
        if constexpr (zero_neighbors) return;
        phi_L = get_value<dir, -1, Sol>(grid, indices);
        phi_R = get_value<dir, 1, Sol>(grid, indices);
      }
      else
      {
        if (boundary == Boundary::LEFT && indices[dir] == 1)
        {
          constexpr bool nonPeriodicLeft = true;
          const auto coeff = nonuniform_stencil_coeff<nonPeriodicLeft>();
          f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
          if constexpr (zero_neighbors) return;
          phi_L = 0;
          phi_R = get_value<dir, 1, Sol>(grid, indices);
        }
        if (boundary == Boundary::RIGHT && indices[dir] == (ncells_1d-2))
        {
          constexpr bool nonPeriodicRight = false;
          const auto coeff = nonuniform_stencil_coeff<nonPeriodicRight>();
          f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
          if constexpr (zero_neighbors) return;
          phi_L = get_value<dir, -1, Sol>(grid, indices);
          phi_R = 0;  
        }
        else
        {
          const auto coeff = uniform_stencil_coeff();
          f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
          if constexpr (zero_neighbors) return;
          phi_L = get_value<dir, -1, Sol>(grid, indices);
          phi_R = get_value<dir, 1, Sol>(grid, indices);
        }
      }
    }
  }
  template<ComponentIndex3D dir, bool zero_neighbors = false>
  KOKKOS_INLINE_FUNCTION
  static void stencil_kernel_masked_uniform(const UniformView_t grid, const UniformIndices_t& indices, const int ncells_1d, 
    real_u_t& phi_L, real_u_t& phi_R, real_u_t& f_L, real_u_t& f_C, real_u_t& f_R, const real_u_t mask, const int boundary, const bool is_periodic)
  {
    // TODO: Improve a bit this function
    real_u_t a(1), b(1), neighbor_mask_L(0), neighbor_mask_R(0);
    if (boundary == Boundary::UNIGRID && is_periodic)
    {
      neighbor_mask_L = get_value_periodic<dir, -1, Mask>(grid, indices, ncells_1d);
      neighbor_mask_R = get_value_periodic<dir, 1, Mask>(grid, indices, ncells_1d);
    }
    else
    {
      neighbor_mask_L = get_value<dir, -1, Mask>(grid, indices);
      neighbor_mask_R = get_value<dir, 1, Mask>(grid, indices);
    }

    if (!is_periodic && indices[dir] == 0)
    {
      constexpr bool nonPeriodicLeft = true;
      const auto coeff = nonuniform_stencil_coeff<nonPeriodicLeft>();
      f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
      if constexpr (zero_neighbors) return;
      phi_L = 0;
      phi_R = get_value<dir, 1, Sol>(grid, indices);  
    }     
    else if (!is_periodic && (indices[dir] == (ncells_1d - 1)))
    {
      constexpr bool nonPeriodicRight = false;
      const auto coeff = nonuniform_stencil_coeff<nonPeriodicRight>();
      f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
      if constexpr (zero_neighbors) return;
      phi_L = get_value<dir, -1, Sol>(grid, indices);
      phi_R = 0;  
    } 
    else
    {
      if (neighbor_mask_L <= 0) 
      {
        a = mask / (mask - neighbor_mask_L);  
        if constexpr (!zero_neighbors)
          phi_L = 0;
      } //else if (neighbor_mask_L < 1) a = 1;  // First-order reconstruction 
      else 
      {
        a = 1;
        if constexpr (!zero_neighbors)
          phi_L = get_value_periodic<dir, -1, Sol>(grid, indices, ncells_1d);
      }
      if (neighbor_mask_R <= 0) 
      {
        b = mask / (mask - neighbor_mask_R);
        if constexpr (!zero_neighbors)
          phi_R = 0;
      } //else if (neighbor_mask_R < 1) b = 1;  // First-order reconstruction 
      else 
      {
        b = 1;
        if constexpr (!zero_neighbors)
          phi_R = get_value_periodic<dir, 1, Sol>(grid, indices, ncells_1d);
      }
      const auto coeff = asymmetric_stencil_coeff(a, b);
      f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
    }
  }

  template <KernelMode kernel_mode, ComponentIndex3D dir, bool zero_neighbors = false>
  KOKKOS_INLINE_FUNCTION
  static void stencil_kernel(const UniformView_t grid, const UniformIndices_t& indices, const int ncells_1d, real_u_t& phi_L, 
    real_u_t& phi_R, real_u_t& f_L, real_u_t& f_C, real_u_t& f_R, const int boundary, const bool is_periodic, const real_u_t mask)
  {

    static_assert((kernel_mode == KernelMode::UNIFORM) | (kernel_mode == KernelMode::MASKED_UNIFORM), "Stencil kernel on uniform grid should be 'UNIFORM' or 'MASKED_UNIFORM'");

    if constexpr (kernel_mode == KernelMode::UNIFORM)
    { 
      stencil_kernel_uniform<dir, zero_neighbors>(grid, indices, ncells_1d, phi_L, phi_R, f_L, f_C, f_R, boundary, is_periodic);
    }
    else if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
    {
      stencil_kernel_masked_uniform<dir, zero_neighbors>(grid, indices, ncells_1d, phi_L, phi_R, f_L, f_C, f_R, mask, boundary,is_periodic);
    }
  }

  template <KernelMode kernel_mode>
  KOKKOS_INLINE_FUNCTION
  static real_u_t operator_kernel(const UniformView_t grid, const UniformIndices_t& indices, const real_u_t phi_C, const int ncells_1d, const Kokkos::Array<real_u_t, 3>& invsize2, const Kokkos::Array<int, 3>& boundary, const Kokkos::Array<bool, 3>& periodic, const real_u_t mask = 0)
  {
    real_u_t result(0), phi_L(0), phi_R(0), f_L(0), f_C(0), f_R(0);

    stencil_kernel<kernel_mode, IX>(grid, indices, ncells_1d, phi_L, phi_R, f_L, f_C, f_R, boundary[IX], periodic[IX], mask);
    result += (f_L*phi_L + f_C*phi_C + f_R*phi_R) * invsize2[IX];
    stencil_kernel<kernel_mode, IY>(grid, indices, ncells_1d, phi_L, phi_R, f_L, f_C, f_R, boundary[IY], periodic[IY], mask);
    result += (f_L*phi_L + f_C*phi_C + f_R*phi_R) * invsize2[IY];
    stencil_kernel<kernel_mode, IZ>(grid, indices, ncells_1d, phi_L, phi_R, f_L, f_C, f_R, boundary[IZ], periodic[IZ], mask);
    result += (f_L*phi_L + f_C*phi_C + f_R*phi_R) * invsize2[IZ];

    return result;
  }

  template <KernelMode kernel_mode, bool zero_neighbors = false>
  KOKKOS_INLINE_FUNCTION
  static real_u_t update_kernel(const UniformView_t grid, const UniformIndices_t& indices, const int ncells_1d, const Kokkos::Array<real_u_t, 3>& invsize2, const Kokkos::Array<int, 3>& boundary, const Kokkos::Array<bool, 3>& periodic, const real_u_t mask)
  {
    real_u_t neighbors(0), stencil_diag_coeff(0), phi_L(0), phi_R(0), f_L(0), f_C(0), f_R(0);

    stencil_kernel<kernel_mode, IX, zero_neighbors>(grid, indices, ncells_1d, phi_L, phi_R, f_L, f_C, f_R, boundary[IX], periodic[IX], mask);
    if constexpr (!zero_neighbors)
      neighbors += (f_L*phi_L + f_R*phi_R) * invsize2[IX];
    stencil_diag_coeff += f_C * invsize2[IX];
    stencil_kernel<kernel_mode, IY, zero_neighbors>(grid, indices, ncells_1d, phi_L, phi_R, f_L, f_C, f_R, boundary[IY], periodic[IY], mask);
    if constexpr (!zero_neighbors)
      neighbors += (f_L*phi_L + f_R*phi_R) * invsize2[IY];
    stencil_diag_coeff += f_C * invsize2[IY];
    stencil_kernel<kernel_mode, IZ, zero_neighbors>(grid, indices, ncells_1d, phi_L, phi_R, f_L, f_C, f_R, boundary[IZ], periodic[IZ], mask);
    if constexpr (!zero_neighbors)
      neighbors += (f_L*phi_L + f_R*phi_R) * invsize2[IZ];
    stencil_diag_coeff += f_C * invsize2[IZ];

    const real_u_t rhs = grid(indices[IX], indices[IY], indices[IZ], Rhs);
    if constexpr (zero_neighbors)
      return rhs / stencil_diag_coeff;
    else
      return (rhs - neighbors) / stencil_diag_coeff;
  }

  template <KernelMode kernel_mode, int initialiser = -1>
  KOKKOS_INLINE_FUNCTION
  static void relax_kernel(UniformView_t grid, const UniformIndices_t& indices, const int ncells_1d, const Kokkos::Array<real_u_t, 3>& invsize2, const Kokkos::Array<int, 3>& boundary, const Kokkos::Array<bool, 3>& periodic)
  {
    constexpr real_u_t w_relax(1.25);

    real_u_t mask(0);
    if constexpr (KernelMode::MASKED_UNIFORM == kernel_mode)
    {
      mask = grid(indices[IX], indices[IY], indices[IZ], Mask);
      if (mask <= 0) return;
    }
    
    real_u_t& solution = grid(indices[IX], indices[IY], indices[IZ], Sol);
    real_u_t solution_update(0), solution_diff(0);
    if constexpr (initialiser >= 0)
    {
      solution_update = update_kernel<kernel_mode, initialiser>(grid, indices, ncells_1d, invsize2, boundary, periodic, mask);
      solution = w_relax * solution_update;
    }
    else 
    {
      solution_update = update_kernel<kernel_mode>(grid, indices, ncells_1d, invsize2, boundary, periodic, mask);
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
    pack_faces<Sol, is_red>(level);
    gauss_seidel_colour<kernel_mode, zero_initialise, is_black>(level);
  }
};

struct StencilRow
{
  real_t off_diag;
  real_t diag;
};
/**
 * @brief Class defining the multigrid scheme 
 */
template<class Theory_impl>
class Multigrid {
public: 
  using level_t = uint8_t;
  using Data = typename Theory_impl::Data;
  Multigrid() = default;
  Multigrid(Theory_impl& theory) : m_theory(theory)
  {this->pdata = theory.pdata;};
  ~Multigrid() = default;
  // Multigrid 
  void solve(UserData& U_, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template <KernelMode kernel_mode, ResidualMode residual_mode = ResidualMode::NONE> real_t V_cycle_uniform(UniformGrid& uniform_grid, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels, const int level_diff = 0);
  template <ResidualMode residual_mode = ResidualMode::NONE> real_t V_cycle_amr(UniformGrid& uniform_grid, const int level, const int coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template<KernelMode kernel_mode> void Prolongation_correction(const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template<VarIndex var_index, bool mask_filter = false> real_t L2_norm(const level_t level, IterationSpace_levels& iterationspace_levels);
  real_t truncation_norm(const level_t level, IterationSpace_levels& iterationspace_levels);
  bool check_parents();
  bool check_neighbors();
  template <KernelMode kernel_mode> void prolongation_from_uniform_grid(UniformGrid& uniform_grids, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comm, Subset_levels& subset_levels);
  template <KernelMode kernel_mode> void injection_from_single_rank_uniform_grid(UniformGrid& uniform_grids, IterationSpace_levels& iterationspace_levels);
  template <KernelMode kernel_mode> void injection_from_distributed_uniform_grid(UniformGrid& uniform_grids, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comm, Subset_levels& subset_levels);
  template <Target target, bool mask_filter, size_t N> void restrict_to_uniform_grid(UniformGrid& uniform_grids, IterationSpace_levels& iterationspace_levels, const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children);
  template <Target target, bool mask_filter, size_t N> void restrict_to_single_rank_uniform_grid(UniformGrid& uniform_grids, IterationSpace_levels& iterationspace_levels, const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children);
  template <Target target, bool mask_filter, size_t N> void restrict_to_distributed_uniform_grid(UniformGrid& uniform_grids, IterationSpace_levels& iterationspace_levels, const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children);
  template <KernelMode kernel_mode, ResidualMode residual_mode = ResidualMode::NONE, bool zero_initialise = false> real_t smoothing(const uint32_t nIterations, const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);                 
  template <KernelMode kernel_mode> void operator_stencil(const level_t level, IterationSpace_levels& iterationspace_levels);
  template <KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z> void operator_stencil(const level_t level, IterationSpace_levels& iterationspace_levels);
  real_t truncation_and_norm(const level_t level, IterationSpace_levels& iterationspace_levels);
  template <bool periodic_x, bool periodic_y, bool periodic_z> real_t truncation_and_norm(const level_t level, IterationSpace_levels& iterationspace_levels);
  template <KernelMode kernel_mode> void residual(const level_t level, IterationSpace_levels& iterationspace_levels); 
  template <KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z> void residual(const level_t level, IterationSpace_levels& iterationspace_levels); 
  template <KernelMode kernel_mode, bool is_red> void residual_color(const level_t level, IterationSpace_levels& iterationspace_levels); 
  template <KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, bool is_red> void residual_color(const level_t level, IterationSpace_levels& iterationspace_levels); 
  template <KernelMode kernel_mode> real_t residual_and_norm(const level_t level, IterationSpace_levels& iterationspace_levels); 
  template <KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z> real_t residual_and_norm(const level_t level, IterationSpace_levels& iterationspace_levels); 
  template <KernelMode kernel_mode, bool is_red> real_t residual_sqr_color(const level_t level, IterationSpace_levels& iterationspace_levels); 
  template <KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, bool is_red> real_t residual_sqr_color(const level_t level, IterationSpace_levels& iterationspace_levels); 
  template <KernelMode kernel_mode, ResidualMode residual_mode = ResidualMode::NONE, bool zero_initialise = false> real_t gauss_seidel(const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template <KernelMode kernel_mode, bool zero_initialise, bool is_red> void gauss_seidel_color(const level_t level, IterationSpace_levels& iterationspace_levels);
  template <KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, bool zero_initialise, bool is_red> void gauss_seidel_color(const level_t level, IterationSpace_levels& iterationspace_levels);
  template <KernelMode kernel_mode, bool zero_initialise = false> void gauss_seidel_black_and_residual_write(const level_t level, IterationSpace_levels& iterationspace_levels);
  template <KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, bool zero_initialise = false> void gauss_seidel_black_and_residual_write(const level_t level, IterationSpace_levels& iterationspace_levels);
  template <KernelMode kernel_mode> real_t gauss_seidel_black_and_residual_reduce(const level_t level, IterationSpace_levels& iterationspace_levels);
  template <KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z> real_t gauss_seidel_black_and_residual_reduce(const level_t level, IterationSpace_levels& iterationspace_levels);
  template <KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, int initialiser = -1, typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static void relax_kernel(Array1_t& U, const Array2_t& Ufulltree, const ForeachCell::CellIndex& iCell, const LightOctree& lmesh, const Kokkos::Array<real_t, 3>& invsize2); 
  template <KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, bool zero_initialise = false, typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static void relax_and_residual_write_kernel(Array1_t& U, const Array2_t& Ufulltree, const ForeachCell::CellIndex& iCell, const LightOctree& lmesh, const Kokkos::Array<real_t, 3>& invsize2); 
  template <KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static real_t relax_and_residual_reduce_kernel(Array1_t& U, const Array2_t& Ufulltree, const ForeachCell::CellIndex& iCell, const LightOctree& lmesh, const Kokkos::Array<real_t, 3>& invsize2); 
  template <KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, bool zero_neighbors = false, typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static real_t update_kernel(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const real_t rhs, const Kokkos::Array<real_t, 3>& invsize2, const LightOctree& lmesh, const real_t mask = 0);
  template <KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static real_t operator_kernel(const Array1_t& U, const Array2_t& Ufulltree, const ForeachCell::CellIndex& iCell, const real_t phi_C, const Kokkos::Array<real_t, 3>& invsize2, const LightOctree& lmesh, const real_t mask = 0); 
  template <KernelMode kernel_mode, ComponentIndex3D dir, bool periodic, bool zero_neighbors = false, typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static StencilRow stencil_kernel(const Array1_t& U, const Array2_t& Ufulltree, const ForeachCell::CellIndex& iCell, const LightOctree& lmesh, const real_t invsize2, const real_t mask = 0); 
  template <bool zero_neighbors, typename Array_t> KOKKOS_INLINE_FUNCTION static void stencil_kernel_uniform(const Array_t& Ufulltree, const CellIndex& iCell_L, const CellIndex& iCell_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R); 
  template <ComponentIndex3D dir, typename Array1_t, typename Array2_t> KOKKOS_INLINE_FUNCTION static void stencil_kernel_amr(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const CellIndex& iCell_L, const CellIndex& iCell_R, const CellIndex::Status& status_L, const CellIndex::Status& status_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R); 
  template <bool zero_neighbors = false, typename Array_t> KOKKOS_INLINE_FUNCTION static void stencil_kernel_masked_uniform(const Array_t& Ufulltree, const real_t mask, const CellIndex& iCell_L, const CellIndex& iCell_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R); 


  void compute_mask(UniformGrid& uniform_grids, const int level_min, const int level_max, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels);
  template<VarIndex_MG Ifields_parents, const VarIndex_MG Ifields_children> void prolongation_and_coarse_fine_transition(level_t level, IterationSpace_levels& iterationspace_levels);

private:
  Theory_impl& m_theory;
  std::shared_ptr<Data> pdata;
  UserData::FieldAccessor_fulltree Usolution, Uresidual, Umask;
};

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
void restriction_from_parents_kernel(Array& U, Kokkos::Array<real_t, N>& result, const CellIndex& iCell, 
  const LightOctree& lmesh, const int ndim, const Kokkos::Array<int, N>& iFields_children) 
{
  static_assert(N > 0, "At least one field is required");

  constexpr real_t inveight = 0.125;
  Kokkos::Array<real_t, N> tmp;
  for (size_t i = 0; i < N; i++)
    result[i] = 0;

  ForeachCell::CellIndex iCell_c0 = iCell.getChildren(lmesh);
  foreach_sibling_scattered( ndim, iCell_c0, lmesh,
    [&]( const ForeachCell::CellIndex& iCell_c )
  {
    if (masked_cell<mask_filter>(U, iCell_c)) return;

    dyablo_tupleify(tmp) = dyablo_at_fields(U, iCell_c, iFields_children);
    accumulate(result, tmp);
  });
  multiply(result, inveight);
}

template< Target target, bool mask_filter, typename Array, size_t N >
void restriction_from_parents(ForeachCell& foreach_cell, Array& U, 
  const level_t level, 
  IterationSpace_levels& iterationspace_levels, 
  const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children) 
{
  static_assert(N > 0, "At least one field is required");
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
    if (masked_cell<mask_filter>(U, iCell)) // Should call at just once, for mask and fields
      return;

    Kokkos::Array<real_t, N> result;
    restriction_from_parents_kernel<mask_filter>(U, result, iCell, lmesh, ndim, iFields_children);
    dyablo_at_fields(U, iCell, iFields_parents) = dyablo_tupleify(result);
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
template <Target target, typename Array_t, size_t N>
void copy_fields(const ForeachCell& foreach_cell, Array_t& U, const level_t level, IterationSpace_levels& iterationspace_levels, const Kokkos::Array<int,N>& iFields_src, const Kokkos::Array<int,N>& iFields_dst)
{
  static_assert(N > 0, "At least one field is required");
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool leaves_ghost = has_leaves_ghost<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool intermediates_ghost = has_intermediates_ghost<target>();

  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell("Copy leaves", iter_space_level,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    dyablo_copy_fields(U, iCell, iFields_src, iFields_dst);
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
template <Target target, typename Array, typename T, size_t N>
void fill_fields(const ForeachCell& foreach_cell, Array& U, const level_t level, IterationSpace_levels& iterationspace_levels, Kokkos::Array<int, N> vars, const Kokkos::Array<T, N>& values)
{
  static_assert(N > 0, "At least one field is required");
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool leaves_ghost = has_leaves_ghost<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool intermediates_ghost = has_intermediates_ghost<target>();

  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell("Fill fields", iter_space_level,
    KOKKOS_LAMBDA(const CellIndex & iCell)
  {
    dyablo_at_fields(U, iCell, vars) = dyablo_tupleify(values);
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

template< real_t coeff, bool has_bigger_neighbors, int Ifield_parent, int Ifield_child, typename Array_t >
KOKKOS_INLINE_FUNCTION
void accumulate_cic(real_t& result, const int32_t dx, const int32_t dy, const int32_t dz, 
                      const Array_t& U, const CellIndex& iCell, const ForeachCell::SearchMode_intermediates& search_neighbor)
{
  CellIndex::Status status;
  auto Ifield_neighbour = Ifield_parent;
  if constexpr (has_bigger_neighbors)
  {
    status = iCell.getNeighborStatus(dx, dy, dz, search_neighbor);
    if (status == CellIndex::Status::BIGGER)
      Ifield_neighbour = Ifield_child;
  }
  else
  {
    if (   (dx && (iCell.i() == 0 || iCell.i() == iCell.bx() - 1) )
        || (dy && (iCell.j() == 0 || iCell.j() == iCell.by() - 1) ) 
        || (dz && (iCell.k() == 0 || iCell.k() == iCell.bz() - 1) )
       ) 
    {
      status = CellIndex::Status::SAME_SIZE;
    }
    else
      status = CellIndex::Status::LOCAL_TO_BLOCK;
  }
  using StatusFilter_t = CellIndex::StatusFilter<CellIndex::Status::BIGGER, CellIndex::Status::SAME_SIZE, CellIndex::Status::LOCAL_TO_BLOCK>;
  CellIndex iCell_n = iCell.getNeighbor<StatusFilter_t>(dx, dy, dz, search_neighbor, status);
  result += coeff * U.at(iCell_n, Ifield_neighbour);
}

template< bool has_bigger_neighbors, int Ifield_parent, int Ifield_child, typename Array_t >
KOKKOS_INLINE_FUNCTION
void cic_interpolation_kernel(const Array_t& U, const LightOctree& lmesh, const CellIndex& iCell) 
{
  constexpr real_t f000 = 27./64;
  constexpr real_t f001 = 9./64.;
  constexpr real_t f011 = 3./64.;
  constexpr real_t f111 = 1./64.;
  const int32_t dx = (iCell.i() % 2) ? 1 : -1;
  const int32_t dy = (iCell.j() % 2) ? 1 : -1;
  const int32_t dz = (iCell.k() % 2) ? 1 : -1;
  ForeachCell::SearchMode_intermediates search_neighbor(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::INVALID);

  auto values = U.at(iCell, Ifield_child, Ifield_parent);
  real_t& out = dyablo_tuple_get<0>(values);
  real_t result = f000 * dyablo_tuple_get<1>(values);
  accumulate_cic<f001, has_bigger_neighbors, Ifield_parent, Ifield_child>(result, dx, 0, 0, U, iCell, search_neighbor);
  accumulate_cic<f001, has_bigger_neighbors, Ifield_parent, Ifield_child>(result, 0, dy, 0, U, iCell, search_neighbor);
  accumulate_cic<f001, has_bigger_neighbors, Ifield_parent, Ifield_child>(result, 0, 0, dz, U, iCell, search_neighbor);
  accumulate_cic<f011, has_bigger_neighbors, Ifield_parent, Ifield_child>(result, dx, dy, 0, U, iCell, search_neighbor);
  accumulate_cic<f011, has_bigger_neighbors, Ifield_parent, Ifield_child>(result, dx, 0, dz, U, iCell, search_neighbor);
  accumulate_cic<f011, has_bigger_neighbors, Ifield_parent, Ifield_child>(result, 0, dy, dz, U, iCell, search_neighbor);
  accumulate_cic<f111, has_bigger_neighbors, Ifield_parent, Ifield_child>(result, dx, dy, dz, U, iCell, search_neighbor);
  out += result;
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

template< real_t coeff, bool mask_filter, bool has_bigger_neighbors, int Ifield_parent, typename Array_t >
KOKKOS_INLINE_FUNCTION
void accumulate_cic_correction(real_t& result, const int32_t dx, const int32_t dy, const int32_t dz, 
                      const Array_t& U, const CellIndex& iCell, const ForeachCell::SearchMode_intermediates& search_neighbor)
{
  CellIndex::Status status;
  if constexpr (has_bigger_neighbors)
  {
    constexpr auto BIGGER_CELL = CellIndex::Status::INVALID;
    status = iCell.getNeighborStatus(dx, dy, dz, search_neighbor);
    if (status == BIGGER_CELL) return;
  }
  else
  {
    if (   (dx && (iCell.i() == 0 || iCell.i() == iCell.bx() - 1) )
        || (dy && (iCell.j() == 0 || iCell.j() == iCell.by() - 1) ) 
        || (dz && (iCell.k() == 0 || iCell.k() == iCell.bz() - 1) )
       ) 
    {
      status = CellIndex::Status::SAME_SIZE;
    }
    else
      status = CellIndex::Status::LOCAL_TO_BLOCK;
  }
  
  using StatusFilter_t = CellIndex::StatusFilter<CellIndex::Status::SAME_SIZE, CellIndex::Status::LOCAL_TO_BLOCK>;
  CellIndex iCell_n = iCell.getNeighbor<StatusFilter_t>(dx, dy, dz, search_neighbor, status);
  if constexpr (mask_filter)
  {
    auto values = U.at(iCell_n, Ifield_parent, Imask);
    const real_t mask = dyablo_tuple_get<1>(values);
    if (mask > 0)
      result += coeff * dyablo_tuple_get<0>(values);
  }
  else
    result += coeff * U.at(iCell_n, Ifield_parent);
}

template< bool mask_filter, bool has_bigger_neighbors, int Ifield_parent, int Ifield_child, typename Array_t >
KOKKOS_INLINE_FUNCTION
void cic_interpolation_correction_kernel(const Array_t& U, const LightOctree& lmesh, const CellIndex& iCell) 
{
  if constexpr (mask_filter)
  {
    const real_t mask = U.at( iCell, Imask );
    if (mask <= 0) return;
  }
  constexpr real_t f000 = 27./64;
  constexpr real_t f001 = 9./64.;
  constexpr real_t f011 = 3./64.;
  constexpr real_t f111 = 1./64.;
  const int32_t dx = (iCell.i() % 2) ? 1 : -1;
  const int32_t dy = (iCell.j() % 2) ? 1 : -1;
  const int32_t dz = (iCell.k() % 2) ? 1 : -1;
  const ForeachCell::SearchMode_intermediates search_neighbor(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::INVALID);

  auto values = U.at( iCell, Ifield_child, Ifield_parent);
  real_t& out = dyablo_tuple_get<0>(values);
  real_t result = f000 * dyablo_tuple_get<1>(values);
  accumulate_cic_correction<f001, mask_filter, has_bigger_neighbors, Ifield_parent>(result, dx, 0, 0, U, iCell, search_neighbor);
  accumulate_cic_correction<f001, mask_filter, has_bigger_neighbors, Ifield_parent>(result, 0, dy, 0, U, iCell, search_neighbor);
  accumulate_cic_correction<f001, mask_filter, has_bigger_neighbors, Ifield_parent>(result, 0, 0, dz, U, iCell, search_neighbor);
  accumulate_cic_correction<f011, mask_filter, has_bigger_neighbors, Ifield_parent>(result, dx, dy, 0, U, iCell, search_neighbor);
  accumulate_cic_correction<f011, mask_filter, has_bigger_neighbors, Ifield_parent>(result, dx, 0, dz, U, iCell, search_neighbor);
  accumulate_cic_correction<f011, mask_filter, has_bigger_neighbors, Ifield_parent>(result, 0, dy, dz, U, iCell, search_neighbor);
  accumulate_cic_correction<f111, mask_filter, has_bigger_neighbors, Ifield_parent>(result, dx, dy, dz, U, iCell, search_neighbor);
  out += result;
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
template <Target target, int Ifield_parent, int Ifield_child, typename Array>
void injection_from_children(const ForeachCell& foreach_cell, Array& U, const LightOctree& lmesh, const level_t level, IterationSpace_levels& iterationspace_levels) 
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
    U.at(iCell, Ifield_child) = U.at( iCell_p, Ifield_parent);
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

template <int Ifield_parent, int Ifield_child, typename Array_t>
KOKKOS_INLINE_FUNCTION
void injection_masked_from_children_kernel(Array_t& U, const CellIndex& iCell, const LightOctree& lmesh)
{
  auto values_child = U.at(iCell, Ifield_child, Imask);
  const real_t mask = dyablo_tuple_get<1>(values_child);
  if (mask <= 0)
    return;
  const CellIndex iCell_p = iCell.getParent(lmesh);
  real_t& value_child = dyablo_tuple_get<0>(values_child);
  auto values_parent = U.at(iCell_p, Ifield_parent, Imask);
  const real_t value_parent = dyablo_tuple_get<0>(values_parent);
  const real_t mask_p = dyablo_tuple_get<1>(values_parent);
  if (mask_p <= 0)
    value_child = 0;
  else
    value_child = value_parent;
}

template <Target target, int Ifield_parent, int Ifield_child, typename Array>
void injection_masked_from_children(const ForeachCell& foreach_cell, Array& U, const LightOctree& lmesh, const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool leaves_ghost = has_leaves_ghost<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool intermediates_ghost = has_intermediates_ghost<target>();
  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell( "Injection", iter_space_level,
    KOKKOS_LAMBDA( const CellIndex& iCell)
  {
    injection_masked_from_children_kernel<Ifield_parent, Ifield_child>(U, iCell, lmesh);
  });
}

template <KernelMode kernel_mode, int Ifield_parent, int Ifield_child, typename Array>
void injection_correction_from_children(const ForeachCell& foreach_cell, Array& U, const LightOctree& lmesh, const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  constexpr Target target = (kernel_mode == KernelMode::MASKED_UNIFORM) ?
                            Target::INTERMEDIATES_LOCAL : Target::LOCALS;
  constexpr bool mask_filter = (kernel_mode == KernelMode::MASKED_UNIFORM);
  if (mask_filter)
    injection_masked_from_children<target, Ifield_parent, Ifield_child>(foreach_cell, U, lmesh, level, iterationspace_levels);
  else
    injection_from_children<target, Ifield_parent, Ifield_child>(foreach_cell, U, lmesh, level, iterationspace_levels);
}

/**
  * @brief Apply Linear prolongation (interpolation) from coarse to fine levels.
  *
  */
template <Target target, int Ifield_parent, int Ifield_child, typename Array>
void prolongation(const ForeachCell& foreach_cell, Array& U, const LightOctree& lmesh, const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool without_leaves = false;
  constexpr bool without_ghosts = false;
  constexpr bool without_intermediates = false;
  constexpr bool with_leaves = true;
  constexpr bool with_intermediates = true;

  // First-order prolongation
  if (leaves_local)
  {
    const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves, without_ghosts, without_intermediates, without_ghosts>(level, U.getShape());
    foreach_cell.foreach_cell( "Interpolation", iter_space_level,
      KOKKOS_LAMBDA( const CellIndex& iCell )
    {
      cic_interpolation_kernel<true, Ifield_parent, Ifield_child>(U, lmesh, iCell);
    });
  }
  if (intermediates_local)
  {
    const auto iter_space_level = iterationspace_levels.getIterationSpace<without_leaves, without_ghosts, with_intermediates, without_ghosts>(level, U.getShape());
    foreach_cell.foreach_cell( "Interpolation", iter_space_level,
      KOKKOS_LAMBDA( const CellIndex& iCell )
    {
      cic_interpolation_kernel<false, Ifield_parent, Ifield_child>(U, lmesh, iCell);
    });
  }
}


template <KernelMode kernel_mode, int Ifield_parent, int Ifield_child, typename Array>
void prolongation_correction(const ForeachCell& foreach_cell, Array& U, const LightOctree& lmesh, const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  constexpr bool leaves_local = (kernel_mode != KernelMode::MASKED_UNIFORM);
  constexpr bool mask_filter = (kernel_mode == KernelMode::MASKED_UNIFORM);
  constexpr bool without_leaves = false;
  constexpr bool without_ghosts = false;
  constexpr bool without_intermediates = false;
  constexpr bool with_leaves = true;
  constexpr bool with_intermediates = true;
  // First-order prolongation
  // On leaves
  if (leaves_local)
  {
    constexpr bool has_bigger_neighbors = (kernel_mode == KernelMode::AMR);
    const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves, without_ghosts, without_intermediates, without_ghosts>(level, U.getShape());
    foreach_cell.foreach_cell( "Interpolation correction", iter_space_level,
      KOKKOS_LAMBDA( const CellIndex& iCell )
    {
      cic_interpolation_correction_kernel<false, has_bigger_neighbors, Ifield_parent, Ifield_child>(U, lmesh, iCell);
    });
  }
  // On intermediates (no bigger neighbour)
  const auto iter_space_level = iterationspace_levels.getIterationSpace<without_leaves, without_ghosts, with_intermediates, without_ghosts>(level, U.getShape());
  foreach_cell.foreach_cell( "Interpolation correction", iter_space_level,
    KOKKOS_LAMBDA( const CellIndex& iCell )
  {
    cic_interpolation_correction_kernel<mask_filter, false, Ifield_parent, Ifield_child>(U, lmesh, iCell);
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
  const int mpi_size = mpi_comm.MPI_Comm_size();
  const bool has_MPI = (mpi_size > 1);
  const level_t level_coarse = amr_mesh.get_level_min();
  const level_t level_max = amr_mesh.get_level_max();
  const real_t epsilon = pdata->MG_eps;
  // Pre-compute accessors for MPI ghost exchanges
  this->Usolution = U_.getAccessor_fulltree({{"solution",0}});
  this->Uresidual = U_.getAccessor_fulltree({{"res",0}});
  this->Umask = U_.getAccessor_fulltree({{"mask",0}});
  // Create uniform grid
  if (!pdata->uniform_grid)
  {
    const bool periodic_x = amr_mesh.getPeriodic(IX);
    const bool periodic_y = amr_mesh.getPeriodic(IY);
    const bool periodic_z = amr_mesh.getPeriodic(IZ);
    const Kokkos::Array<bool, 3> periodic{periodic_x, periodic_y, periodic_z};
    pdata->uniform_grid = std::make_unique<UniformGrid>(iterationspace_levels, level_coarse, pdata->level_nompi, pdata->U.getShape(), periodic, 
              pdata->xmin, pdata->xmax, pdata->ymin, pdata->ymax, pdata->zmin, pdata->zmax, mpi_comm);
  }
  UniformGrid& uniform_grid = *pdata->uniform_grid;
  uniform_grid.reset_mask();
  if (has_MPI)
    uniform_grid.update_amr_to_unigrid_indices<Target::LOCALS>(foreach_cell, iterationspace_levels, pdata->U.getShape());
  
  if (mpi_rank == 0) printf("Coarse Multigrid\n");
  real_t residual_value = residual_and_norm<KernelMode::UNIFORM>(level_coarse, iterationspace_levels);
  if (mpi_rank == 0) printf("Level %d Initial residual %.8e\n", level_coarse, residual_value);
  constexpr bool without_mask_filter = false; 
  
  // Truncation error
  operator_stencil<KernelMode::UNIFORM>(level_coarse, iterationspace_levels); // Operator stored in residual
  restrict_to_uniform_grid<Target::LOCALS, without_mask_filter>(uniform_grid, iterationspace_levels, kokkos_array<int>(Sol, Rhs), kokkos_array<int>(Isolution, Iresidual));
  uniform_grid.pack_faces<Sol>(uniform_grid.get_level_max());
  real_t truncation = uniform_grid.truncation_and_norm(uniform_grid.get_level_max());
  const real_t threshold = epsilon * truncation;
  constexpr bool is_red = true;
  do
  {   
    // V cycle outputs the sum of residual sqared on BLACK cells (fused with last Red-Black GS sweep)
    residual_value = V_cycle_uniform<KernelMode::UNIFORM, ResidualMode::REDUCE>(uniform_grid, iterationspace_levels, ghost_comms, subset_levels);
    // Need to add contribution from RED cells 
    residual_value += residual_sqr_color<KernelMode::UNIFORM, is_red>(level_coarse, iterationspace_levels);
    if (has_MPI) mpi_comm.MPI_Allreduce( &residual_value, &residual_value, 1, MpiComm::MPI_Op_t::SUM );
    residual_value = Kokkos::sqrt(residual_value);
    if (mpi_rank == 0) printf("Level %d, | Residual = %.8e | Threshold = %.8e |\n", level_coarse, residual_value, threshold);
  } while (residual_value > threshold);
  multigrid_utils::copy_fields<Target::ALL>(foreach_cell, pdata->Ufulltree, level_coarse, iterationspace_levels, kokkos_array<int>(Isolution), kokkos_array<int>(Ifield));
  if (has_MPI)
    uniform_grid.update_amr_to_unigrid_indices<Target::INTERMEDIATES_LOCAL>(foreach_cell, iterationspace_levels, pdata->U.getShape()); // TODO: Adapt to mask filtering

  if (mpi_rank == 0) printf("AMR Multigrid\n");
  for (level_t ilevel = level_coarse+1; ilevel <= level_max; ilevel++) 
  {
    const int coarsest_amr_level = - 1 + ilevel - pdata->mg_amr_level_range;
    compute_mask(uniform_grid, coarsest_amr_level, ilevel, iterationspace_levels, ghost_comms, subset_levels); // TODO: compute_mask should also filter the iOcts?

    multigrid_utils::injection_from_children<Target::LOCALS, Isolution, Iresidual>(foreach_cell, pdata->Ufulltree, lmesh, ilevel, iterationspace_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(this->Uresidual, ilevel, ghost_comms, subset_levels, mpi_comm);
    prolongation_and_coarse_fine_transition<Iresidual, Isolution>(ilevel, iterationspace_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(this->Usolution, ilevel, ghost_comms, subset_levels, mpi_comm);
    // Truncation
    operator_stencil<KernelMode::AMR>(ilevel, iterationspace_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(this->Uresidual, ilevel, ghost_comms, subset_levels, mpi_comm);
    multigrid_utils::restriction_from_parents<Target::INTERMEDIATES_LOCAL, without_mask_filter>(foreach_cell, pdata->Ufulltree, ilevel - 1, iterationspace_levels, kokkos_array<int>(Isolution, Irhs), kokkos_array<int>(Isolution, Iresidual));
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(this->Usolution, ilevel - 1, ghost_comms, subset_levels, mpi_comm);
    const real_t truncation = truncation_and_norm(ilevel - 1, iterationspace_levels);
    const real_t threshold = epsilon * truncation;
    
    do
    { 
      residual_value = V_cycle_amr<ResidualMode::REDUCE>(uniform_grid, ilevel, coarsest_amr_level, iterationspace_levels, ghost_comms, subset_levels);
      residual_value += residual_sqr_color<KernelMode::AMR, is_red>(ilevel, iterationspace_levels);
      if (has_MPI) mpi_comm.MPI_Allreduce( &residual_value, &residual_value, 1, MpiComm::MPI_Op_t::SUM );
      residual_value = Kokkos::sqrt(residual_value);
      if (mpi_rank == 0) printf("Level %d, | Residual = %.8e | Threshold = %.8e |\n", ilevel, residual_value, threshold);
    } while (residual_value > threshold);

    multigrid_utils::copy_fields<Target::ALL>(foreach_cell, pdata->Ufulltree, ilevel, iterationspace_levels, kokkos_array<int>(Isolution), kokkos_array<int>(Ifield));
  }
}


template<class Theory_impl> 
template<KernelMode kernel_mode, ResidualMode residual_mode>
real_t Multigrid<Theory_impl>::V_cycle_uniform(UniformGrid& uniform_grid, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels, const int level_diff)
{
  static_assert((kernel_mode == KernelMode::UNIFORM) | (kernel_mode == KernelMode::MASKED_UNIFORM), "KernelMode in V_cycle_uniform should be 'UNIFORM' or 'MASKED_UNIFORM'");

  ForeachCell& foreach_cell = pdata->foreach_cell; 
  const level_t level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  constexpr bool mask_filter = (kernel_mode == KernelMode::MASKED_UNIFORM);
  constexpr bool zero_initialise = mask_filter;
  constexpr bool is_red = true;
  constexpr Target target = (KernelMode::UNIFORM == kernel_mode) ? Target::LOCALS : Target::INTERMEDIATES_LOCAL;

  smoothing<kernel_mode, ResidualMode::WRITE, zero_initialise>(pdata->Npre, level_coarse, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<target>(this->Usolution, level_coarse, ghost_comms, subset_levels, mpi_comm);
  residual_color<kernel_mode, is_red>(level_coarse, iterationspace_levels);
  
  restrict_to_uniform_grid<target, mask_filter>(uniform_grid, iterationspace_levels, kokkos_array<int>(Rhs), kokkos_array<int>(Iresidual));
  uniform_grid.V_cycle<kernel_mode>(pdata->Npre, pdata->Npost, level_diff);
  prolongation_from_uniform_grid<kernel_mode>(uniform_grid, iterationspace_levels, ghost_comms, subset_levels);

  multigrid_utils::exchange_ghosts_at_level<target>(this->Usolution, level_coarse, ghost_comms, subset_levels, mpi_comm);
  const real_t residual_sqr_black = smoothing<kernel_mode, residual_mode>(pdata->Npost, level_coarse, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<target>(this->Usolution, level_coarse, ghost_comms, subset_levels, mpi_comm);
  return residual_sqr_black;
}

template<class Theory_impl>
template<ResidualMode residual_mode> 
real_t Multigrid<Theory_impl>::V_cycle_amr(UniformGrid& uniform_grid, const int level_max, const int coarsest_level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels)
{
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const level_t level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  const level_t level_min = (level_coarse > coarsest_level) ? level_coarse : coarsest_level;
  constexpr bool with_mask_filter = true;
  constexpr bool zero_initialise = true;
  constexpr bool is_red = true;

  // Fine Pre-smoothing + restriction of residual
  smoothing<KernelMode::AMR, ResidualMode::WRITE>(pdata->Npre, level_max, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(this->Usolution, level_max, ghost_comms, subset_levels, mpi_comm);
  residual_color<KernelMode::AMR, is_red>(level_max, iterationspace_levels);
  multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(this->Uresidual, level_max, ghost_comms, subset_levels, mpi_comm);
  multigrid_utils::restriction_from_parents<Target::INTERMEDIATES_LOCAL, with_mask_filter>(foreach_cell, pdata->Ufulltree, level_max - 1, iterationspace_levels, kokkos_array<int>(Irhs), kokkos_array<int>(Iresidual));

  // Fine to coarse sweep
  for (level_t level = level_max - 1; level > level_min; level--)
  {
    smoothing<KernelMode::MASKED_UNIFORM, ResidualMode::WRITE, zero_initialise>(pdata->Npre, level, iterationspace_levels, ghost_comms, subset_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(this->Usolution, level, ghost_comms, subset_levels, mpi_comm);
    residual_color<KernelMode::MASKED_UNIFORM, is_red>(level, iterationspace_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(this->Uresidual, level, ghost_comms, subset_levels, mpi_comm);
    multigrid_utils::restriction_from_parents<Target::INTERMEDIATES_LOCAL, with_mask_filter>(foreach_cell, pdata->Ufulltree, level - 1, iterationspace_levels, kokkos_array<int>(Irhs), kokkos_array<int>(Iresidual));
  }

  // Coarse solve
  if (level_coarse > coarsest_level)
  {
    const level_t level_diff = level_coarse - coarsest_level;
    V_cycle_uniform<KernelMode::MASKED_UNIFORM, ResidualMode::NONE>(uniform_grid, iterationspace_levels, ghost_comms, subset_levels, level_diff);
  }
  else
  {
    smoothing<KernelMode::MASKED_UNIFORM, ResidualMode::NONE, zero_initialise>(pdata->Npre, level_min, iterationspace_levels, ghost_comms, subset_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(this->Usolution, level_min, ghost_comms, subset_levels, mpi_comm);
  }

  // Coarse to fine sweep
  for (level_t level = level_min + 1; level < level_max; level++)
  {
    Prolongation_correction<KernelMode::MASKED_UNIFORM>(level, iterationspace_levels, ghost_comms, subset_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(this->Usolution, level, ghost_comms, subset_levels, mpi_comm);
    smoothing<KernelMode::MASKED_UNIFORM>(pdata->Npost, level, iterationspace_levels, ghost_comms, subset_levels);
    multigrid_utils::exchange_ghosts_at_level<Target::INTERMEDIATES_LOCAL>(this->Usolution, level, ghost_comms, subset_levels, mpi_comm);
  }

  // Fine correction + Post smoothing
  Prolongation_correction<KernelMode::AMR>(level_max, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(this->Usolution, level_max, ghost_comms, subset_levels, mpi_comm);
  const real_t residual_sqr_black = smoothing<KernelMode::AMR, residual_mode>(pdata->Npost, level_max, iterationspace_levels, ghost_comms, subset_levels);
  multigrid_utils::exchange_ghosts_at_level<Target::LOCALS>(this->Usolution, level_max, ghost_comms, subset_levels, mpi_comm);
  
  return residual_sqr_black;
}


template<class Theory_impl> 
template<KernelMode kernel_mode> 
void Multigrid<Theory_impl>::Prolongation_correction(const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels)
{
  constexpr Target target = (kernel_mode == KernelMode::MASKED_UNIFORM) ? 
                            Target::INTERMEDIATES_LOCAL : Target::LOCALS;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  
  multigrid_utils::injection_correction_from_children<kernel_mode, Isolution, Iresidual>(foreach_cell, pdata->Ufulltree, lmesh, level, iterationspace_levels);
  multigrid_utils::exchange_ghosts_at_level<target>(this->Uresidual, level, ghost_comms, subset_levels, mpi_comm);
  multigrid_utils::prolongation_correction<kernel_mode, Iresidual, Isolution>(foreach_cell, pdata->Ufulltree, lmesh, level, iterationspace_levels);
}

template<class Theory_impl> 
template< Target target, bool mask_filter, size_t N >
void Multigrid<Theory_impl>::restrict_to_uniform_grid(
  UniformGrid& uniform_grids, 
  IterationSpace_levels& iterationspace_levels,
  const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children) 
{
  static_assert(N > 0, "At least one field is required");
  const int ntasks = uniform_grids.ntasks_at_level(uniform_grids.get_level_max());
  if (ntasks == 1)
    restrict_to_single_rank_uniform_grid<target, mask_filter>(uniform_grids, iterationspace_levels, iFields_parents, iFields_children);
  else
    restrict_to_distributed_uniform_grid<target, mask_filter>(uniform_grids, iterationspace_levels, iFields_parents, iFields_children);
}

template<bool mask_filter, typename Array_t, size_t N>
KOKKOS_INLINE_FUNCTION
void restriction_kernel(const Array_t& U, Kokkos::Array<real_u_t, N>& result, const CellIndex& iCell, const Kokkos::Array<int, N>& iFields_children)
{
  const ForeachCell::SearchMode_local search_local(ForeachCell::SearchMode_local::ASSERT);
  Kokkos::Array<real_u_t,N> tmp;
  for (size_t n(0); n < N; n++)
    result[n] = 0;
  for (int16_t dz = 0; dz < 2; dz++)
  for (int16_t dy = 0; dy < 2; dy++)
  for (int16_t dx = 0; dx < 2; dx++)
  {
    using StatusFilter_t = CellIndex::StatusFilter<CellIndex::Status::LOCAL_TO_BLOCK>;
    CellIndex iCell_n = iCell.getNeighbor<StatusFilter_t>(dx,dy,dz, search_local);
    if (masked_cell<mask_filter>(U, iCell_n)) continue; // TODO: call .at just once for fields and mask
    
    dyablo_tupleify(tmp) = dyablo_at_fields(U, iCell_n, iFields_children);
    accumulate(result, tmp);
  }
}

template<class Theory_impl> 
template< Target target, bool mask_filter, size_t N >
void Multigrid<Theory_impl>::restrict_to_single_rank_uniform_grid(
  UniformGrid& uniform_grids, 
  IterationSpace_levels& iterationspace_levels,
  const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children) 
{
  static_assert(N > 0, "At least one field is required");
  const auto& U = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const level_t level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  const level_t level_grid_max = uniform_grids.get_level_max();
  auto grid = uniform_grids.at_level(level_grid_max);
  const size_t ncells_1d = grid.extent(0);

  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool without_leaves_ghost = false;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_intermediates_ghost = false;

  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level_coarse, U.getShape());
  // Count number of cells to send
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

  auto buffer_data = uniform_grids.get_buffer_data(recv_sizes*N);
  auto buffer_indices = uniform_grids.get_buffer_indices(recv_sizes);

  Kokkos::parallel_for("Restriction", size_to_send, 
    KOKKOS_LAMBDA( const uint32_t index)
  {
    constexpr real_u_t inv_eight = 0.125; 
    uint32_t iOct = index/nbCellsPerBlock;
    uint32_t idx = index%nbCellsPerBlock;
    uint32_t k = idx/(b*b);
    uint32_t j = (idx - k*b*b)/b;
    uint32_t i = idx - j*b - k*b*b;
    uint32_t idx_c = 2*(i + 2*b*(j + 2*k*b));
    CellIndex iCell = iter_space_level.getCellIndex(iOct, idx_c, 2*i, 2*j, 2*k);

    Kokkos::Array<real_u_t,N> result;
    restriction_kernel<mask_filter>(U, result, iCell, iFields_children);
    for (size_t n(0); n < N; n++)
      buffer_data(offset_data + N*index + n) = result[n]*inv_eight;

    auto lc = lmesh.get_logical_coords(iCell.iOct());
    buffer_indices(offset_index + index) = b*lc[IX] + i + ncells_1d*(b*lc[IY] + j) + ncells_1d*ncells_1d*(b*lc[IZ] + k);
  });

  if (has_MPI)
  {
    #ifdef MPI_IS_CUDA_AWARE 
      Kokkos::fence();
      mpi_comm.MPI_Allgatherv_inplace(buffer_indices.data(), cells_sizes.data());
      mpi_comm.MPI_Allgatherv_inplace(buffer_data.data(), cells_data_sizes.data());
      Kokkos::fence();
    #else
      auto tmp_indices_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), buffer_indices);
      mpi_comm.MPI_Allgatherv_inplace(tmp_indices_host.data(), cells_sizes.data());
      Kokkos::deep_copy(buffer_indices, tmp_indices_host);
      auto tmp_cells_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), buffer_data);
      mpi_comm.MPI_Allgatherv_inplace(tmp_cells_host.data(), cells_data_sizes.data());
      Kokkos::deep_copy(buffer_data, tmp_cells_host);
    #endif
  }

  Kokkos::parallel_for("Copy back to grid", recv_sizes*N,
    KOKKOS_LAMBDA (const int index)
  {
    const int indice = index / N;
    const int n = index % N;
    const int idx = buffer_indices(indice);
    const int k = idx / (ncells_1d*ncells_1d);
    const int j = (idx - k*ncells_1d*ncells_1d) / ncells_1d;
    const int i = idx - k*ncells_1d*ncells_1d - j*ncells_1d; 
    grid(i, j, k, iFields_parents[n]) = buffer_data(index);
  });
}

template<class Theory_impl> 
template< Target target, bool mask_filter, size_t N >
void Multigrid<Theory_impl>::restrict_to_distributed_uniform_grid(
  UniformGrid& uniform_grids, 
  IterationSpace_levels& iterationspace_levels,
  const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children) 
{
  static_assert(N > 0, "At least one field is required");
  const auto& U = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const level_t level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  const level_t level_grid_max = uniform_grids.get_level_max();
  auto grid = uniform_grids.at_level(level_grid_max);

  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool without_leaves_ghost = false;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_intermediates_ghost = false;

  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level_coarse, U.getShape());
  const uint32_t b = iter_space_level.bx() / 2;
  const uint32_t nbCellsPerBlock = b*b*b;

  auto send_sizes = uniform_grids.get_send_sizes();
  const int total_send_count = std::accumulate( send_sizes.begin(), send_sizes.end(), 0 );
  auto send_data = uniform_grids.get_data_send_from_amr<N>();
  auto send_octs = uniform_grids.get_send_octs();
  Kokkos::parallel_for("Restriction", total_send_count, 
    KOKKOS_LAMBDA( const uint32_t index)
  {
    constexpr real_u_t inv_eight = 0.125; 
    const ForeachCell::SearchMode_local search_local(ForeachCell::SearchMode_local::ASSERT);

    uint32_t iOct_raw = index/nbCellsPerBlock;
    uint32_t idx = index%nbCellsPerBlock;
    uint32_t iOct = send_octs(iOct_raw);
    uint32_t k = idx/(b*b);
    uint32_t j = (idx - k*b*b)/b;
    uint32_t i = idx - j*b - k*b*b;
    uint32_t idx_c = 2*(i + 2*b*(j + 2*k*b));
    CellIndex iCell = iter_space_level.getCellIndex(iOct, idx_c, 2*i, 2*j, 2*k);

    Kokkos::Array<real_u_t,N> result;
    restriction_kernel<mask_filter>(U, result, iCell, iFields_children);
    for (size_t n(0); n < N; n++)
      send_data(index + total_send_count*n) = result[N - 1 - n]*inv_eight; // Reverse order, useful for our communication design purposes
  });

  auto recv_sizes = uniform_grids.get_recv_sizes();
  const int total_recv_count = std::accumulate( recv_sizes.begin(), recv_sizes.end(), 0 );
  auto recv_data = uniform_grids.get_buffer_data(total_recv_count*N);

  // Reuse the same 1-field buffer for all communications: this avoids expensive warm-ups for multiple communications
  auto send_buffer = Kokkos::subview(send_data, std::make_pair(0, total_send_count));
  auto recv_buffer = Kokkos::subview(recv_data, std::make_pair(0, total_recv_count));
  for (size_t n = 0; n < N; n++)
  {
    auto target_send = Kokkos::subview(send_data, std::make_pair(n*total_send_count, (n+1)*total_send_count));
    if (n == 0)
      Kokkos::fence();
    else // Copy to the correct buffer location for MPI comm (first reordered field is already at the right place)
      Kokkos::deep_copy(send_buffer, target_send);

    uniform_grids.exchange_coarse_to_unigrid();
    // Copy field to right location
    auto target_recv = Kokkos::subview(recv_data, std::make_pair((N-1-n)*total_recv_count, (N-n)*total_recv_count));
    if (n != (N - 1)) // Need to move data from recv buffer to actual location after MPI comm (last reordered field does not need to move)
      Kokkos::deep_copy(target_recv, recv_buffer);
  }

  const int ntasks = uniform_grids.ntasks_at_level(level_grid_max);
  const int ntasks_1d = std::cbrt(ntasks);
  const int ncells_1d_tot = 1 << level_grid_max;
  const int ncells_1d = ncells_1d_tot / ntasks_1d;
  auto recv_indices = uniform_grids.get_buffer_indices(total_recv_count);
  Kokkos::parallel_for("Copy back to grid", total_recv_count*N,
    KOKKOS_LAMBDA (const int index)
  {
    const int indice = index % total_recv_count;
    const int n = index / total_recv_count;
    const int idx = recv_indices(indice);
    const int k = idx / (ncells_1d*ncells_1d);
    const int j = (idx - k*ncells_1d*ncells_1d) / ncells_1d;
    const int i = idx - k*ncells_1d*ncells_1d - j*ncells_1d; 
    grid(i + 1, j + 1, k + 1, iFields_parents[n]) = recv_data(indice + total_recv_count*n);
  });
}

template<class Theory_impl>
template<KernelMode kernel_mode>
void Multigrid<Theory_impl>::prolongation_from_uniform_grid(
  UniformGrid& uniform_grids,
  IterationSpace_levels& iterationspace_levels,
  const GhostCommPair& ghost_comm, 
  Subset_levels& subset_levels)
{
  constexpr Target target = (kernel_mode == KernelMode::MASKED_UNIFORM) ?
                            Target::INTERMEDIATES_LOCAL : Target::LOCALS;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const int level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  MpiComm mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  auto Ufulltree = pdata->Ufulltree;
  const int ntasks = uniform_grids.ntasks_at_level(uniform_grids.get_level_max());
  if (ntasks == 1)
    injection_from_single_rank_uniform_grid<kernel_mode>(uniform_grids, iterationspace_levels);
  else
    injection_from_distributed_uniform_grid<kernel_mode>(uniform_grids, iterationspace_levels, ghost_comm, subset_levels);

  multigrid_utils::exchange_ghosts_at_level<target>(this->Uresidual, level_coarse, ghost_comm, subset_levels, mpi_comm);
  multigrid_utils::prolongation_correction<kernel_mode, Iresidual, Isolution>(foreach_cell, Ufulltree, lmesh, level_coarse, iterationspace_levels);
}

template<class Theory_impl>
template<KernelMode kernel_mode>
void Multigrid<Theory_impl>::injection_from_single_rank_uniform_grid(
  UniformGrid& uniform_grids,
  IterationSpace_levels& iterationspace_levels)
{
  constexpr Target target = (kernel_mode == KernelMode::MASKED_UNIFORM) ?
                            Target::INTERMEDIATES_LOCAL : Target::LOCALS; 
  constexpr bool mask_filter = (kernel_mode == KernelMode::MASKED_UNIFORM);
  const auto& U = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const level_t level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  const level_t level_grid_max = uniform_grids.get_level_max();
  const auto grid = uniform_grids.at_level(level_grid_max);
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool leaves_ghost = has_leaves_ghost<target>();
  constexpr bool intermediates_local = has_intermediates_local<target>();
  constexpr bool intermediates_ghost = has_intermediates_ghost<target>();
  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, leaves_ghost, intermediates_local, intermediates_ghost>(level_coarse, U.getShape());
  foreach_cell.foreach_cell( "Prolong to coarse cells", iter_space_level,
    KOKKOS_LAMBDA( const CellIndex& iCell)
  {
    auto values = U.at(iCell, Iresidual, Imask);
    const real_t mask = dyablo_tuple_get<1>(values);
    if (masked_cell<mask_filter>(mask))
      return;
    real_t& value = dyablo_tuple_get<0>(values);
    const auto lc = lmesh.get_logical_coords(iCell.iOct());
    const int b = iCell.bx();
    const int i = b*lc[IX] + iCell.i();
    const int j = b*lc[IY] + iCell.j(); 
    const int k = b*lc[IZ] + iCell.k();
    const real_t result = UniformGrid::injection_kernel<mask_filter>(grid, i, j, k);
    value = result;
  });
}

template<class Theory_impl>
template<KernelMode kernel_mode>
void Multigrid<Theory_impl>::injection_from_distributed_uniform_grid(
  UniformGrid& uniform_grids,
  IterationSpace_levels& iterationspace_levels,
  const GhostCommPair& ghost_comms, 
  Subset_levels& subset_levels)
{
  constexpr Target target = (kernel_mode == KernelMode::MASKED_UNIFORM) ?
                            Target::INTERMEDIATES_LOCAL : Target::LOCALS;
  constexpr bool mask_filter = (kernel_mode == KernelMode::MASKED_UNIFORM);
  ForeachCell& foreach_cell = pdata->foreach_cell;
  MpiComm mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  const int mpi_rank = mpi_comm.MPI_Comm_rank();
  auto send_sizes = uniform_grids.get_recv_sizes(); // Inverted ordered compared to restriction
  const int total_send_count = std::accumulate( send_sizes.begin(), send_sizes.end(), 0 );
  const int level_grid_max = uniform_grids.get_level_max();
  const int ntasks = uniform_grids.ntasks_at_level(level_grid_max);
  auto recv_data = uniform_grids.get_data_send_from_amr();
  auto grid_coarse = uniform_grids.at_level(level_grid_max);
  const int N = grid_coarse.extent(0) - 2;
  // Pack and send coarse data to other ranks
  if (mpi_rank < ntasks)
  {
    auto send_indices = uniform_grids.get_indices_recv_from_amr();
    auto send_data = uniform_grids.get_buffer_data(total_send_count);
    Kokkos::parallel_for("Pack coarse data", send_indices.size(),
      KOKKOS_LAMBDA (int index)
    {
      const int idx = send_indices(index);
      const int k = idx / (N*N);
      const int j = (idx - k*N*N)/N;
      const int i = idx - k*N*N - j*N;
      if (masked_cell<mask_filter>(grid_coarse, i+1, j+1, k+1))
        send_data(index) = 0;
      else
        send_data(index) = grid_coarse(i+1, j+1, k+1, Sol);
    });
    Kokkos::fence();
  }
  uniform_grids.exchange_unigrid_to_coarse();

  // Direct injection from coarse grid
  const int level_coarse = foreach_cell.get_amr_mesh().get_level_min();
  auto Ufulltree = pdata->Ufulltree;
  auto iter_space = Ufulltree.getShape();
  constexpr bool leaves_local = has_leaves_local<target>();
  constexpr bool without_leaves_ghost = false;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_intermediates_ghost = false;
  const auto iter_space_level = iterationspace_levels.getIterationSpace<leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level_coarse, iter_space);
  const uint32_t b = iter_space.bx;
  const uint32_t b_coarse = b / 2;
  const int nbCellsPerBlock = b * b * b;
  const int nbCoarseCellsPerBlock = b_coarse * b_coarse * b_coarse;
  const int nbOcts = iter_space_level.iOct_count();
  auto send_octs = uniform_grids.get_send_octs();
  Kokkos::parallel_for("Injection", nbOcts*nbCellsPerBlock,
    KOKKOS_LAMBDA (int index)
  {
    const size_t iOct_raw = index / nbCellsPerBlock;
    index  = index % nbCellsPerBlock;
    const auto iOct = iter_space_level.getOct(send_octs(iOct_raw));  
    uint32_t k = index / (b*b);
    uint32_t j = (index - k*b*b) / b;
    uint32_t i = index - k*b*b - j*b;
    const CellIndex iCell(iOct, i, j, k, b, b, b);
    
    auto values = Ufulltree.at(iCell, Iresidual, Imask);
    const real_t mask = dyablo_tuple_get<1>(values);
    if (masked_cell<mask_filter>(mask)) // TODO: no need when filtering is enabled
      return;
    real_t& value = dyablo_tuple_get<0>(values);
    i /= 2;
    j /= 2;
    k /= 2;
    const uint32_t idx_coarse_local = i + b_coarse * (j + b_coarse * k);
    const uint32_t index_coarse = iOct_raw * nbCoarseCellsPerBlock + idx_coarse_local;
    value = recv_data(index_coarse); 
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
template<VarIndex var_index, bool mask_filter>
real_t Multigrid<Theory_impl>::L2_norm(const level_t level, IterationSpace_levels& iterationspace_levels)
{
  const auto& U = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  real_t tmp_sqr(0);

  constexpr bool with_leaves_local = true;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_leaves_ghost = false;
  constexpr bool without_intermediates_ghost = false;
  const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, U.getShape());
  foreach_cell.reduce_cell("Compute residual norm", iter_space_level,
    KOKKOS_LAMBDA(const CellIndex & iCell, real_t & update_tmp_sqr)
  {
    auto values = U.at(iCell, var_index, Imask);
    const real_t mask = dyablo_tuple_get<1>(values);
    if (masked_cell<mask_filter>(mask)) return;
    const real_t value = dyablo_tuple_get<0>(values);
    const real_t tmp = value;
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
  real_t truncation_sqr(0);
  constexpr bool with_intermediates_local = true;
  constexpr bool without_leaves_local = false;
  constexpr bool without_leaves_ghost = false;
  constexpr bool without_intermediates_ghost = false;

  const auto iter_space_level = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, U.getShape());
  foreach_cell.reduce_cell("Compute truncation norm", iter_space_level,
    KOKKOS_LAMBDA(const CellIndex & iCell, real_t & update_truncation_sqr)
  {
    auto values = U.at(iCell, Irhs, Iresidual);
    const real_t rhs = dyablo_tuple_get<0>(values);
    const real_t residual = dyablo_tuple_get<1>(values);
    const real_t truncation_tmp = rhs - residual;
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
    U.at(iCell, Imask)= -1;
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
    const level_t level_grid_min = level_grid_max - (level_coarse - level_min) + 1;
    restrict_to_uniform_grid<Target::INTERMEDIATES_LOCAL, without_mask_filter>(uniform_grids, iterationspace_levels, kokkos_array<int>(Mask), kokkos_array<int>(Imask));
    for (int level = level_grid_max - 1; level >= level_grid_min; level--)
    {
      uniform_grids.pack_all<Mask>(level + 1);
      Kokkos::fence();
      const int ntasks_fine = uniform_grids.ntasks_at_level(level + 1);
      const int ntasks_coarse = uniform_grids.ntasks_at_level(level);
      if (ntasks_fine > ntasks_coarse)
      {
        uniform_grids.restriction<without_mask_filter, Mask_coarse, Mask>(level);
        uniform_grids.exchange_all(level+1);
        uniform_grids.gather<Mask_coarse, Mask>(level);
      }
      else
      {
        uniform_grids.restriction<without_mask_filter, Mask, Mask>(level);
        uniform_grids.exchange_all(level+1);
      }
    }
    uniform_grids.pack_all<Mask>(level_grid_min);
    Kokkos::fence();
    uniform_grids.unpack_all<Mask>(level_grid_max);
    uniform_grids.start_exchange_all(level_grid_min);
    for (int level = level_grid_max - 1; level > level_grid_min; level--)
      uniform_grids.unpack_all<Mask>(level);

    uniform_grids.finalise_exchange_all(level_grid_min);
    uniform_grids.unpack_all<Mask>(level_grid_min);
  }
}

template< int Ifield_parent, int Ifield_child, typename Array_t >
KOKKOS_INLINE_FUNCTION
void accumulate_cic_leaves(real_t& result, const int32_t dx, const int32_t dy, const int32_t dz, 
                      const Array_t& U, const CellIndex& iCell, const ForeachCell::SearchMode_intermediates& search_neighbor, bool* bigger = nullptr)
{
  auto iCell_n_status = iCell.getNeighborStatus( dx, dy, dz, search_neighbor);
  bool is_bigger = (iCell_n_status == CellIndex::Status::BIGGER);
  auto Ifield_neighbour = is_bigger ? Ifield_child : Ifield_parent;
  using StatusFilter_t = CellIndex::StatusFilter<CellIndex::Status::BIGGER, CellIndex::Status::SAME_SIZE, CellIndex::Status::LOCAL_TO_BLOCK>;
  const CellIndex iCell_n = iCell.getNeighbor<StatusFilter_t>(dx, dy, dz, search_neighbor, iCell_n_status);
  result = U.at( iCell_n, Ifield_neighbour );
  if (bigger)
    *bigger = is_bigger;
}

template<class Theory_impl>
template<VarIndex_MG Ifield_parent, const VarIndex_MG Ifield_child>
void Multigrid<Theory_impl>::prolongation_and_coarse_fine_transition(level_t level, IterationSpace_levels& iterationspace_levels)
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
    ForeachCell::SearchMode_intermediates search_neighbor(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::GETLEAF);
    const int32_t dx = (iCell.i() % 2) ? 1 : -1;
    const int32_t dy = (iCell.j() % 2) ? 1 : -1;
    const int32_t dz = (iCell.k() % 2) ? 1 : -1;
    Kokkos::Array<real_t, 8> neighbour_values;
    // Get neighbour values
    bool bigger_x(false), bigger_y(false), bigger_z(false);

    neighbour_values[0] = Ufulltree.at( iCell, Ifield_parent );
    accumulate_cic_leaves<Ifield_parent, Ifield_child>(neighbour_values[1], dx, 0, 0, Ufulltree, iCell, search_neighbor, &bigger_x);
    accumulate_cic_leaves<Ifield_parent, Ifield_child>(neighbour_values[2], 0, dy, 0, Ufulltree, iCell, search_neighbor, &bigger_y);
    accumulate_cic_leaves<Ifield_parent, Ifield_child>(neighbour_values[3], dx, dy, 0, Ufulltree, iCell, search_neighbor);
    accumulate_cic_leaves<Ifield_parent, Ifield_child>(neighbour_values[4], 0, 0, dz, Ufulltree, iCell, search_neighbor, &bigger_z);
    accumulate_cic_leaves<Ifield_parent, Ifield_child>(neighbour_values[5], dx, 0, dz, Ufulltree, iCell, search_neighbor);
    accumulate_cic_leaves<Ifield_parent, Ifield_child>(neighbour_values[6], 0, dy, dz, Ufulltree, iCell, search_neighbor);
    accumulate_cic_leaves<Ifield_parent, Ifield_child>(neighbour_values[7], dx, dy, dz, Ufulltree, iCell, search_neighbor);

    auto values = U.at(iCell, Ifield_child, Iphix, Iphiy, Iphiz);
    real_t& result = dyablo_tuple_get<0>(values);
    real_t& phix = dyablo_tuple_get<1>(values);
    real_t& phiy = dyablo_tuple_get<2>(values);
    real_t& phiz = dyablo_tuple_get<3>(values);

    // Store prolongation result
    constexpr real_t f000 = 27./64;
    constexpr real_t f001 = 9./64.;
    constexpr real_t f011 = 3./64.;
    constexpr real_t f111 = 1./64.;
    result +=  f000*neighbour_values[0]
              +f001*(neighbour_values[1] + neighbour_values[2] + neighbour_values[4]) 
              +f011*(neighbour_values[3] + neighbour_values[5] + neighbour_values[6])
              +f111*neighbour_values[7];

    // Store coarse-fine interface
    constexpr real_t f1 = 9./32;
    constexpr real_t f2 = 3./32;
    constexpr real_t f3 = 1./32;
    if (bigger_x)
    {
      phix =  f1*(neighbour_values[0] + neighbour_values[1])
            + f2*(neighbour_values[2] + neighbour_values[3] + neighbour_values[4] + neighbour_values[5])
            + f3*(neighbour_values[6] + neighbour_values[7]);
    }

    if (bigger_y)
    {
      phiy =  f1*(neighbour_values[0] + neighbour_values[2])
            + f2*(neighbour_values[1] + neighbour_values[3] + neighbour_values[4] + neighbour_values[6])
            + f3*(neighbour_values[5] + neighbour_values[7]);
    }

    if (bigger_z)
    {
      phiz =  f1*(neighbour_values[0] + neighbour_values[4])
            + f2*(neighbour_values[1] + neighbour_values[2] + neighbour_values[5] + neighbour_values[6])
            + f3*(neighbour_values[3] + neighbour_values[7]);
    }
  });
  multigrid_utils::prolongation<Target::INTERMEDIATES_LOCAL, Ifield_parent, Ifield_child>(foreach_cell, pdata->Ufulltree, lmesh, level, iterationspace_levels);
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
real_t Multigrid<Theory_impl>::residual_and_norm(const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  auto& amr_mesh = pdata->foreach_cell.get_amr_mesh();
  const Kokkos::Array<bool, 3> periodic{amr_mesh.getPeriodic(IX), amr_mesh.getPeriodic(IY), amr_mesh.getPeriodic(IZ)};
  if (periodic[IX] && periodic[IY] && periodic[IZ])
    return residual_and_norm<kernel_mode, true, true, true>(level, iterationspace_levels);
  else 
    return residual_and_norm<kernel_mode, false, false, false>(level, iterationspace_levels);
}

template<class Theory_impl>
template<KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z>
real_t Multigrid<Theory_impl>::residual_and_norm(const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  static_assert(kernel_mode == KernelMode::UNIFORM || kernel_mode == KernelMode::AMR, "Residual_and_norm only supports 'UNIFORM' and 'AMR' kernel modes");

  auto& U = pdata->U;
  auto& Ufulltree = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  auto& amr_mesh = foreach_cell.get_amr_mesh();
  const LightOctree& lmesh = amr_mesh.getLightOctree();
  const MpiComm& mpi_comm = amr_mesh.getMpiComm();
  const auto iter_space = Ufulltree.getShape();
  const uint32_t nocts1d = 1u << level;
  const real_t size_x = (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx);
  const real_t size_y = (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by);
  const real_t size_z = (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz);
  constexpr real_t one = 1;
  const Kokkos::Array<real_t, 3> invsize2 = {one/(size_x*size_x), one/(size_y*size_y), one/(size_z*size_z)};
  constexpr bool with_leaves_local = true;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_leaves_local = false;
  constexpr bool without_intermediates_local = false;
  constexpr bool without_leaves_ghost = false;
  constexpr bool without_intermediates_ghost = false;
  real_t res_sqr(0); 

  if constexpr (kernel_mode == KernelMode::UNIFORM)
  {
    const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.reduce_cell( "Residual and norm", iter_space_level,
      KOKKOS_LAMBDA(const CellIndex& iCell, real_t& update_res_sqr)
    {
      auto values = Ufulltree.at(iCell, Isolution, Irhs);
      const real_t phi_C = dyablo_tuple_get<0>(values);
      const real_t rhs = dyablo_tuple_get<1>(values);
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh);
      const real_t res = rhs - operator_value;
      update_res_sqr += res*res;
    }, Kokkos::Sum<real_t>(res_sqr));
  }
  else //if constexpr (kernel_mode == KernelMode::AMR)
  {
    real_t res_sqr_leaves(0), res_sqr_inter(0);
    const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, without_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.reduce_cell( "Residual and norm", iter_space_level,
      KOKKOS_LAMBDA(const CellIndex& iCell, real_t& update_res_sqr)
    {
      auto values = U.at(iCell, Isolution, Irhs);
      const real_t phi_C = dyablo_tuple_get<0>(values);
      const real_t rhs = dyablo_tuple_get<1>(values);
      const real_t operator_value = operator_kernel<KernelMode::AMR, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh);
      const real_t res = rhs - operator_value;
      update_res_sqr += res*res;
    }, Kokkos::Sum<real_t>(res_sqr_leaves));
    const auto iter_space_level_inter = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.reduce_cell( "Residual and norm", iter_space_level_inter,
      KOKKOS_LAMBDA(const CellIndex & iCell, real_t& update_res_sqr)
    {
      auto values = Ufulltree.at(iCell, Isolution, Irhs);
      const real_t phi_C = dyablo_tuple_get<0>(values);
      const real_t rhs = dyablo_tuple_get<1>(values);
      const real_t operator_value = operator_kernel<KernelMode::AMR, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh);
      const real_t res = rhs - operator_value;
      update_res_sqr += res*res;
    }, Kokkos::Sum<real_t>(res_sqr_inter));
    res_sqr = res_sqr_leaves + res_sqr_inter;
  }
  const bool has_MPI = mpi_comm.MPI_Comm_size() > 1;
  if (has_MPI)
    mpi_comm.MPI_Allreduce( &res_sqr, &res_sqr, 1, MpiComm::MPI_Op_t::SUM );
  return Kokkos::sqrt(res_sqr);
}

template<class Theory_impl>
template<KernelMode kernel_mode, bool is_red>
real_t Multigrid<Theory_impl>::residual_sqr_color(const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  auto& amr_mesh = pdata->foreach_cell.get_amr_mesh();
  const Kokkos::Array<bool, 3> periodic{amr_mesh.getPeriodic(IX), amr_mesh.getPeriodic(IY), amr_mesh.getPeriodic(IZ)};
  if (periodic[IX] && periodic[IY] && periodic[IZ])
    return residual_sqr_color<kernel_mode, true, true, true, is_red>(level, iterationspace_levels);
  else 
    return residual_sqr_color<kernel_mode, false, false, false, is_red>(level, iterationspace_levels);
}

template<class Theory_impl>
template<KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, bool is_red>
real_t Multigrid<Theory_impl>::residual_sqr_color(const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  static_assert(kernel_mode == KernelMode::UNIFORM || kernel_mode == KernelMode::AMR, "Residual_and_norm only supports 'UNIFORM' and 'AMR' kernel modes");

  auto& U = pdata->U;
  auto& Ufulltree = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  auto& amr_mesh = foreach_cell.get_amr_mesh();
  const LightOctree& lmesh = amr_mesh.getLightOctree();
  const auto iter_space = Ufulltree.getShape();
  const uint32_t nocts1d = 1u << level;
  const real_t size_x = (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx);
  const real_t size_y = (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by);
  const real_t size_z = (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz);
  constexpr real_t one = 1;
  const Kokkos::Array<real_t, 3> invsize2 = {one/(size_x*size_x), one/(size_y*size_y), one/(size_z*size_z)};
  constexpr bool with_leaves = true;
  constexpr bool with_intermediates = true;
  constexpr bool without_leaves = false;
  constexpr bool without_intermediates = false;
  real_t res_sqr(0); 

  if constexpr (kernel_mode == KernelMode::UNIFORM)
  {
    IterationSpace_gauss_seidel_level<is_red, with_leaves, with_intermediates> gs_space_level(iterationspace_levels, level, iter_space);
    foreach_cell.reduce_cell( "Residual and norm", gs_space_level,
      KOKKOS_LAMBDA(const CellIndex& iCell, real_t& update_res_sqr)
    {
      auto values = Ufulltree.at(iCell, Isolution, Irhs);
      const real_t phi_C = dyablo_tuple_get<0>(values);
      const real_t rhs = dyablo_tuple_get<1>(values);
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh);
      const real_t res = rhs - operator_value;
      update_res_sqr += res*res;
    }, Kokkos::Sum<real_t>(res_sqr));
  }
  else //if constexpr (kernel_mode == KernelMode::AMR)
  {
    real_t res_sqr_leaves(0), res_sqr_inter(0);
    IterationSpace_gauss_seidel_level<is_red, with_leaves, without_intermediates> gs_space_level(iterationspace_levels, level, iter_space);
    foreach_cell.reduce_cell( "Residual and norm", gs_space_level,
      KOKKOS_LAMBDA(const CellIndex& iCell, real_t& update_res_sqr)
    {
      auto values = U.at(iCell, Isolution, Irhs);
      const real_t phi_C = dyablo_tuple_get<0>(values);
      const real_t rhs = dyablo_tuple_get<1>(values);
      const real_t operator_value = operator_kernel<KernelMode::AMR, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh);
      const real_t res = rhs - operator_value;
      update_res_sqr += res*res;
    }, Kokkos::Sum<real_t>(res_sqr_leaves));
    IterationSpace_gauss_seidel_level<is_red, without_leaves, with_intermediates> gs_space_level_inter(iterationspace_levels, level, iter_space);
    foreach_cell.reduce_cell( "Residual and norm", gs_space_level_inter,
      KOKKOS_LAMBDA(const CellIndex & iCell, real_t& update_res_sqr)
    {
      auto values = Ufulltree.at(iCell, Isolution, Irhs);
      const real_t phi_C = dyablo_tuple_get<0>(values);
      const real_t rhs = dyablo_tuple_get<1>(values);
      const real_t operator_value = operator_kernel<KernelMode::AMR, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh);
      const real_t res = rhs - operator_value;
      update_res_sqr += res*res;
    }, Kokkos::Sum<real_t>(res_sqr_inter));
    res_sqr = res_sqr_leaves + res_sqr_inter;
  }
  return res_sqr;
}

template<class Theory_impl>
template<KernelMode kernel_mode>
void Multigrid<Theory_impl>::residual(const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  auto& amr_mesh = pdata->foreach_cell.get_amr_mesh();
  const Kokkos::Array<bool, 3> periodic{amr_mesh.getPeriodic(IX), amr_mesh.getPeriodic(IY), amr_mesh.getPeriodic(IZ)}; 
  if (periodic[IX] && periodic[IY] && periodic[IZ])
    residual<kernel_mode, true, true, true>(level, iterationspace_levels);
  else 
    residual<kernel_mode, false, false, false>(level, iterationspace_levels);
}

template<class Theory_impl>
template<KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z>
void Multigrid<Theory_impl>::residual(const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  static_assert(kernel_mode < KernelMode::COUNT, "KernelMode only supports 'UNIFORM', 'AMR' or 'MASKED_UNIFORM'");

  auto& U = pdata->U;
  auto& Ufulltree = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const auto iter_space = Ufulltree.getShape();
  const uint32_t nocts1d = 1u << level;
  const real_t size_x = (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx);
  const real_t size_y = (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by);
  const real_t size_z = (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz);
  constexpr real_t one = 1;
  const Kokkos::Array<real_t, 3> invsize2 = {one/(size_x*size_x), one/(size_y*size_y), one/(size_z*size_z)};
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
      auto values = Ufulltree.at(iCell, Iresidual, Irhs, Isolution);
      real_t& residual = dyablo_tuple_get<0>(values);
      const real_t rhs = dyablo_tuple_get<1>(values);
      const real_t phi_C = dyablo_tuple_get<2>(values);
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh);
      residual = rhs - operator_value;
    });
  }
  else if constexpr (kernel_mode == KernelMode::AMR)
  {
    const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, without_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Residual", iter_space_level,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      auto values = U.at(iCell, Iresidual, Irhs, Isolution);
      real_t& residual = dyablo_tuple_get<0>(values);
      const real_t rhs = dyablo_tuple_get<1>(values);
      const real_t phi_C = dyablo_tuple_get<2>(values);
      const real_t operator_value = operator_kernel<KernelMode::AMR, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh);
      residual = rhs - operator_value;
    });
    const auto iter_space_level_inter = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Residual", iter_space_level_inter,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      auto values = Ufulltree.at(iCell, Iresidual, Irhs, Isolution);
      real_t& residual = dyablo_tuple_get<0>(values);
      const real_t rhs = dyablo_tuple_get<1>(values);
      const real_t phi_C = dyablo_tuple_get<2>(values);
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh);
      residual = rhs - operator_value;
    });
  }
  else if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
  {
    const auto iter_space_level = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Residual", iter_space_level,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      auto values = Ufulltree.at(iCell, Iresidual, Irhs, Isolution, Imask);
      real_t& residual = dyablo_tuple_get<0>(values);
      const real_t rhs = dyablo_tuple_get<1>(values);
      const real_t phi_C = dyablo_tuple_get<2>(values);
      const real_t mask = dyablo_tuple_get<3>(values);
      if (mask <= 0) return;
      const real_t operator_value = operator_kernel<KernelMode::MASKED_UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh, mask);
      residual = rhs - operator_value;
    });
  }
}

template<class Theory_impl>
template<KernelMode kernel_mode, bool is_red>
void Multigrid<Theory_impl>::residual_color(const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  auto& amr_mesh = pdata->foreach_cell.get_amr_mesh();
  const Kokkos::Array<bool, 3> periodic{amr_mesh.getPeriodic(IX), amr_mesh.getPeriodic(IY), amr_mesh.getPeriodic(IZ)}; 
  if (periodic[IX] && periodic[IY] && periodic[IZ])
    residual_color<kernel_mode, true, true, true, is_red>(level, iterationspace_levels);
  else 
    residual_color<kernel_mode, false, false, false, is_red>(level, iterationspace_levels);
}

template<class Theory_impl>
template<KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, bool is_red>
void Multigrid<Theory_impl>::residual_color(const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  static_assert(kernel_mode < KernelMode::COUNT, "KernelMode only supports 'UNIFORM', 'AMR' or 'MASKED_UNIFORM'");

  auto& U = pdata->U;
  auto& Ufulltree = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const auto iter_space = Ufulltree.getShape();
  const uint32_t nocts1d = 1u << level;
  const real_t size_x = (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx);
  const real_t size_y = (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by);
  const real_t size_z = (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz);
  constexpr real_t one = 1;
  const Kokkos::Array<real_t, 3> invsize2 = {one/(size_x*size_x), one/(size_y*size_y), one/(size_z*size_z)};
  constexpr bool with_leaves = true;
  constexpr bool with_intermediates = true;
  constexpr bool without_leaves = false;
  constexpr bool without_intermediates = false;

  if constexpr (kernel_mode == KernelMode::UNIFORM)
  {
    IterationSpace_gauss_seidel_level<is_red, with_leaves, with_intermediates> gs_space_level(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell( "Residual color", gs_space_level,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      auto values = Ufulltree.at(iCell, Iresidual, Irhs, Isolution);
      real_t& residual = dyablo_tuple_get<0>(values);
      const real_t rhs = dyablo_tuple_get<1>(values);
      const real_t phi_C = dyablo_tuple_get<2>(values);
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh);
      residual = rhs - operator_value;
    });
  }
  else if constexpr (kernel_mode == KernelMode::AMR)
  {
    IterationSpace_gauss_seidel_level<is_red, with_leaves, without_intermediates> gs_space_level(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell( "Residual color", gs_space_level,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      auto values = U.at(iCell, Iresidual, Irhs, Isolution);
      real_t& residual = dyablo_tuple_get<0>(values);
      const real_t rhs = dyablo_tuple_get<1>(values);
      const real_t phi_C = dyablo_tuple_get<2>(values);
      const real_t operator_value = operator_kernel<KernelMode::AMR, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh);
      residual = rhs - operator_value;
    });
    IterationSpace_gauss_seidel_level<is_red, without_leaves, with_intermediates> gs_space_level_inter(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell( "Residual color", gs_space_level_inter,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      auto values = Ufulltree.at(iCell, Iresidual, Irhs, Isolution);
      real_t& residual = dyablo_tuple_get<0>(values);
      const real_t rhs = dyablo_tuple_get<1>(values);
      const real_t phi_C = dyablo_tuple_get<2>(values);
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh);
      residual = rhs - operator_value;
    });
  }
  else if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
  {
    IterationSpace_gauss_seidel_level<is_red, without_leaves, with_intermediates> gs_space_level(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell( "Residual color", gs_space_level,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      auto values = Ufulltree.at(iCell, Iresidual, Irhs, Isolution, Imask);
      real_t& residual = dyablo_tuple_get<0>(values);
      const real_t rhs = dyablo_tuple_get<1>(values);
      const real_t phi_C = dyablo_tuple_get<2>(values);
      const real_t mask = dyablo_tuple_get<3>(values);
      if (mask <= 0) return;
      const real_t operator_value = operator_kernel<KernelMode::MASKED_UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh, mask);
      residual = rhs - operator_value;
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
  auto& amr_mesh = pdata->foreach_cell.get_amr_mesh();
  const Kokkos::Array<bool, 3> periodic{amr_mesh.getPeriodic(IX), amr_mesh.getPeriodic(IY), amr_mesh.getPeriodic(IZ)}; 
  if (periodic[IX] && periodic[IY] && periodic[IZ])
    operator_stencil<kernel_mode, true, true, true>(level, iterationspace_levels);
  else 
    operator_stencil<kernel_mode, false, false, false>(level, iterationspace_levels);
}

template<class Theory_impl>
template<KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z>
void Multigrid<Theory_impl>::operator_stencil(const level_t level, IterationSpace_levels& iterationspace_levels) 
{  
  static_assert(kernel_mode < KernelMode::COUNT, "KernelMode only supports 'UNIFORM', 'AMR' or 'MASKED_UNIFORM'");
  
  auto& U = pdata->U;
  auto& Ufulltree = pdata->Ufulltree;
  const auto iter_space = Ufulltree.getShape();
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const uint32_t nocts1d = 1u << level;
  const real_t size_x = (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx);
  const real_t size_y = (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by);
  const real_t size_z = (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz);
  constexpr real_t one = 1;
  const Kokkos::Array<real_t, 3> invsize2 = {one/(size_x*size_x), one/(size_y*size_y), one/(size_z*size_z)};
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
      auto values = Ufulltree.at(iCell, Iresidual, Isolution);
      real_t& residual = dyablo_tuple_get<0>(values);
      const real_t phi_C = dyablo_tuple_get<1>(values);
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh);
      residual = operator_value;
    });
  }
  else if constexpr (kernel_mode == KernelMode::AMR)
  {
    const auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, without_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Operator", iter_space_level,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      auto values = U.at(iCell, Iresidual, Isolution);
      real_t& residual = dyablo_tuple_get<0>(values);
      const real_t phi_C = dyablo_tuple_get<1>(values);
      const real_t operator_value = operator_kernel<KernelMode::AMR, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh);
      residual = operator_value;
    });
    const auto iter_space_level_inter = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Operator", iter_space_level_inter,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      auto values = Ufulltree.at(iCell, Iresidual, Isolution);
      real_t& residual = dyablo_tuple_get<0>(values);
      const real_t phi_C = dyablo_tuple_get<1>(values);
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh);
      residual = operator_value;
    });
  }
  else if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
  {
    const auto iter_space_level = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, iter_space);
    foreach_cell.foreach_cell( "Operator", iter_space_level,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      auto values = Ufulltree.at(iCell, Iresidual, Isolution, Imask);
      real_t& residual = dyablo_tuple_get<0>(values);
      const real_t phi_C = dyablo_tuple_get<1>(values);
      const real_t mask = dyablo_tuple_get<2>(values);
      if (mask <= 0) return;
      const real_t operator_value = operator_kernel<KernelMode::MASKED_UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh, mask);
      residual = operator_value;
    });
  }
}

template<class Theory_impl>
real_t Multigrid<Theory_impl>::truncation_and_norm(const level_t level, IterationSpace_levels& iterationspace_levels) 
{ 
  auto& amr_mesh = pdata->foreach_cell.get_amr_mesh();
  const Kokkos::Array<bool, 3> periodic{amr_mesh.getPeriodic(IX), amr_mesh.getPeriodic(IY), amr_mesh.getPeriodic(IZ)}; 
  if (periodic[IX] && periodic[IY] && periodic[IZ])
    return truncation_and_norm<true, true, true>(level, iterationspace_levels);
  else 
    return truncation_and_norm<false, false, false>(level, iterationspace_levels);
}

template<class Theory_impl>
template<bool periodic_x, bool periodic_y, bool periodic_z>
real_t Multigrid<Theory_impl>::truncation_and_norm(const level_t level, IterationSpace_levels& iterationspace_levels) 
{  
  //TODO: Maybe simplify masked_uniform because no need to check for mask values, just if neighbour is leaf  
  auto& U = pdata->U;
  auto& Ufulltree = pdata->Ufulltree;
  const auto iter_space = Ufulltree.getShape();
  ForeachCell& foreach_cell = pdata->foreach_cell;
  auto& amr_mesh = foreach_cell.get_amr_mesh();
  const LightOctree& lmesh = amr_mesh.getLightOctree();
  const MpiComm& mpi_comm = amr_mesh.getMpiComm();
  const uint32_t nocts1d = 1u << level;
  const real_t size_x = (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx);
  const real_t size_y = (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by);
  const real_t size_z = (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz);
  constexpr real_t one = 1;
  const Kokkos::Array<real_t, 3> invsize2 = {one/(size_x*size_x), one/(size_y*size_y), one/(size_z*size_z)};
  constexpr bool with_intermediates_local = true;
  constexpr bool without_leaves_local = false;
  constexpr bool without_leaves_ghost = false;
  constexpr bool without_intermediates_ghost = false;
  real_t trunc_sqr(0); 

  const auto iter_space_level = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, iter_space);
  foreach_cell.reduce_cell( "Truncation and norm", iter_space_level,
    KOKKOS_LAMBDA(const CellIndex& iCell, real_t& update_trunc_sqr)
  {
    auto values = Ufulltree.at(iCell, Isolution, Irhs);
    const real_t phi_C = dyablo_tuple_get<0>(values);
    const real_t rhs = dyablo_tuple_get<1>(values);
    const real_t operator_value = operator_kernel<KernelMode::MASKED_UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, phi_C, invsize2, lmesh, 0);
    const real_t tmp = rhs - operator_value;
    update_trunc_sqr += tmp*tmp;
  }, Kokkos::Sum<real_t>(trunc_sqr));
  const bool has_MPI = mpi_comm.MPI_Comm_size() > 1;
  if (has_MPI)
    mpi_comm.MPI_Allreduce( &trunc_sqr, &trunc_sqr, 1, MpiComm::MPI_Op_t::SUM );
  return Kokkos::sqrt(trunc_sqr);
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
template <KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, typename Array1_t, typename Array2_t>
KOKKOS_INLINE_FUNCTION
real_t Multigrid<Theory_impl>::operator_kernel(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const real_t phi_C, const Kokkos::Array<real_t, 3>& invsize2, const LightOctree& lmesh, const real_t mask) 
{
  real_t result(0);

  const auto rx = stencil_kernel<kernel_mode, IX, periodic_x>(U, Ufulltree, iCell, lmesh, invsize2[IX], mask);
  result += rx.off_diag + rx.diag * phi_C;
  const auto ry = stencil_kernel<kernel_mode, IY, periodic_y>(U, Ufulltree, iCell, lmesh, invsize2[IY], mask);
  result += ry.off_diag + ry.diag * phi_C;
  const auto rz = stencil_kernel<kernel_mode, IZ, periodic_z>(U, Ufulltree, iCell, lmesh, invsize2[IZ], mask);
  result += rz.off_diag + rz.diag * phi_C;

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
template <KernelMode kernel_mode, ResidualMode residual_mode, bool zero_initialise>
real_t Multigrid<Theory_impl>::smoothing(const uint32_t nIterations, const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comm, Subset_levels& subset_levels) 
{
  static_assert(!( (kernel_mode != KernelMode::MASKED_UNIFORM) && zero_initialise), "Cannot zero initialise non-masked level");
  static_assert(!( (residual_mode == ResidualMode::REDUCE) && zero_initialise), "Cannot reduce residual and zero initialised in same smoothing step");
  if constexpr (kernel_mode >= KernelMode::COUNT)
    static_assert(kernel_mode < KernelMode::COUNT, "Kernel mode support");  
  
  DYABLO_ASSERT_HOST_DEBUG( nIterations > 0, "Need a positive number of iterations" );
  const MpiComm& mpi_comm = pdata->foreach_cell.get_amr_mesh().getMpiComm();
  constexpr Target target = (KernelMode::MASKED_UNIFORM == kernel_mode) ? Target::INTERMEDIATES_LOCAL : Target::LOCALS;
  real_t residual_sqr_black(0);
  constexpr bool compute_neighbors = false;
  for (uint32_t i(0u); i < nIterations; i++) 
  {
    if (zero_initialise && i == 0) // First red sweep with zero initialisation
      gauss_seidel<kernel_mode, ResidualMode::NONE, zero_initialise>(level, iterationspace_levels, ghost_comm, subset_levels);
    else if ((residual_mode == ResidualMode::WRITE) && nIterations == 1) // For only one iteration, with zero initialisation and black residual write
      gauss_seidel<kernel_mode, ResidualMode::WRITE, zero_initialise>(level, iterationspace_levels, ghost_comm, subset_levels);
    else if ((residual_mode != ResidualMode::NONE) && i == (nIterations - 1)) // Last black sweep with either write or reduce residual
      residual_sqr_black = gauss_seidel<kernel_mode, residual_mode, compute_neighbors>(level, iterationspace_levels, ghost_comm, subset_levels);
    else // Regular GS with no residual computation
      gauss_seidel<kernel_mode, ResidualMode::NONE, compute_neighbors>(level, iterationspace_levels, ghost_comm, subset_levels);
    if (i < (nIterations - 1)) multigrid_utils::exchange_ghosts_at_level<target>(this->Usolution, level, ghost_comm, subset_levels, mpi_comm);
  }
  return residual_sqr_black;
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
template< KernelMode kernel_mode, ResidualMode residual_mode, bool zero_initialise > 
real_t Multigrid<Theory_impl>::gauss_seidel(const level_t level, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comm, Subset_levels& subset_levels)
{
  static_assert(!( (kernel_mode != KernelMode::MASKED_UNIFORM) && zero_initialise), "Cannot zero initialise non-masked level");
  static_assert(!( (residual_mode == ResidualMode::REDUCE) && zero_initialise), "Cannot output residual and zero initialised in same smoothing step");  
  const MpiComm& mpi_comm = pdata->foreach_cell.get_amr_mesh().getMpiComm();
  constexpr Target target = (KernelMode::MASKED_UNIFORM == kernel_mode) ? Target::INTERMEDIATES_LOCAL : Target::LOCALS;
  constexpr bool is_red = true;
  constexpr bool is_black = false;
  real_t residual_sqr(0);

  // Red
  gauss_seidel_color<kernel_mode, zero_initialise, is_red>(level, iterationspace_levels);
  multigrid_utils::exchange_ghosts_at_level<target>(this->Usolution, level, ghost_comm, subset_levels, mpi_comm);
  // Black
  if constexpr (residual_mode == ResidualMode::WRITE)
    gauss_seidel_black_and_residual_write<kernel_mode, zero_initialise>(level, iterationspace_levels);
  else if constexpr (residual_mode == ResidualMode::REDUCE)
    residual_sqr = gauss_seidel_black_and_residual_reduce<kernel_mode>(level, iterationspace_levels);
  else // if (residual_mode == ResidualMode::NONE)
    gauss_seidel_color<kernel_mode, zero_initialise, is_black>(level, iterationspace_levels); 
  return residual_sqr;
}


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
  auto& amr_mesh = pdata->foreach_cell.get_amr_mesh();
  const Kokkos::Array<bool, 3> periodic{amr_mesh.getPeriodic(IX), amr_mesh.getPeriodic(IY), amr_mesh.getPeriodic(IZ)}; 
  if (periodic[IX] && periodic[IY] && periodic[IZ])
    gauss_seidel_color<kernel_mode, true, true, true, zero_initialise, is_red>(level, iterationspace_levels);
  else 
    gauss_seidel_color<kernel_mode, false, false, false, zero_initialise, is_red>(level, iterationspace_levels);
}

template<class Theory_impl>
template< KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, bool zero_initialise, bool is_red >
void Multigrid<Theory_impl>::gauss_seidel_color(const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  auto& U = pdata->U;
  auto& Ufulltree = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const auto iter_space = Ufulltree.getShape();
  const uint32_t nocts1d = 1u << level;
  const real_t size_x = (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx);
  const real_t size_y = (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by);
  const real_t size_z = (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz);
  constexpr real_t one = 1;
  const Kokkos::Array<real_t, 3> invsize2 = {one/(size_x*size_x), one/(size_y*size_y), one/(size_z*size_z)};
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
      relax_kernel<KernelMode::UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, lmesh, invsize2);
    });
  }
  else if constexpr (KernelMode::AMR == kernel_mode)
  {
    IterationSpace_gauss_seidel_level<is_red, with_leaves, without_intermediates> gs_space_level_leaves(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell("Gauss-Seidel", gs_space_level_leaves,
      KOKKOS_LAMBDA(const CellIndex& iCell)
    {
      relax_kernel<KernelMode::AMR, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, lmesh, invsize2);
    });
    IterationSpace_gauss_seidel_level<is_red, without_leaves, with_intermediates> gs_space_level_intermediates(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell("Gauss-Seidel", gs_space_level_intermediates,
      KOKKOS_LAMBDA(const CellIndex& iCell)
    {
      relax_kernel<KernelMode::UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, lmesh, invsize2);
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
      relax_kernel<kernel_mode, periodic_x, periodic_y, periodic_z, initialiser>(U, Ufulltree, iCell, lmesh, invsize2);
    });
  }
}

template<class Theory_impl>
template< KernelMode kernel_mode, bool zero_initialise >
void Multigrid<Theory_impl>::gauss_seidel_black_and_residual_write(const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  auto& amr_mesh = pdata->foreach_cell.get_amr_mesh();
  const Kokkos::Array<bool, 3> periodic{amr_mesh.getPeriodic(IX), amr_mesh.getPeriodic(IY), amr_mesh.getPeriodic(IZ)}; 
  if (periodic[IX] && periodic[IY] && periodic[IZ])
    gauss_seidel_black_and_residual_write<kernel_mode, true, true, true, zero_initialise>(level, iterationspace_levels);
  else 
    gauss_seidel_black_and_residual_write<kernel_mode, false, false, false, zero_initialise>(level, iterationspace_levels);
} 

template<class Theory_impl>
template< KernelMode kernel_mode >
real_t Multigrid<Theory_impl>::gauss_seidel_black_and_residual_reduce(const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  static_assert( (kernel_mode == KernelMode::UNIFORM) || (kernel_mode == KernelMode::AMR), "For GS + Residual, KernelMode must be UNIFORM or AMR");
  auto& amr_mesh = pdata->foreach_cell.get_amr_mesh();
  const Kokkos::Array<bool, 3> periodic{amr_mesh.getPeriodic(IX), amr_mesh.getPeriodic(IY), amr_mesh.getPeriodic(IZ)}; 
  if (periodic[IX] && periodic[IY] && periodic[IZ])
    return gauss_seidel_black_and_residual_reduce<kernel_mode, true, true, true>(level, iterationspace_levels);
  else 
    return gauss_seidel_black_and_residual_reduce<kernel_mode, false, false, false>(level, iterationspace_levels);
} 

template<class Theory_impl>
template< KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, bool zero_initialise >
void Multigrid<Theory_impl>::gauss_seidel_black_and_residual_write(const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  auto& U = pdata->U;
  auto& Ufulltree = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const auto iter_space = Ufulltree.getShape();
  const uint32_t nocts1d = 1u << level;
  const real_t size_x = (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx);
  const real_t size_y = (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by);
  const real_t size_z = (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz);
  constexpr real_t one = 1;
  const Kokkos::Array<real_t, 3> invsize2 = {one/(size_x*size_x), one/(size_y*size_y), one/(size_z*size_z)};
  constexpr bool with_leaves = true;
  constexpr bool with_intermediates = true;
  constexpr bool without_leaves = false;
  constexpr bool without_intermediates = false;
  constexpr bool is_black = false;

  if (KernelMode::UNIFORM == kernel_mode)
  {
    IterationSpace_gauss_seidel_level<is_black, with_leaves, with_intermediates> gs_space_level(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell("Gauss-Seidel and residual", gs_space_level,
      KOKKOS_LAMBDA(const CellIndex& iCell)
    {
      relax_and_residual_write_kernel<KernelMode::UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, lmesh, invsize2);
    });
  }
  else if constexpr (KernelMode::AMR == kernel_mode)
  {
    IterationSpace_gauss_seidel_level<is_black, with_leaves, without_intermediates> gs_space_level_leaves(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell("Gauss-Seidel and residual", gs_space_level_leaves,
      KOKKOS_LAMBDA(const CellIndex& iCell)
    {
      relax_and_residual_write_kernel<KernelMode::AMR, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, lmesh, invsize2);
    });
    IterationSpace_gauss_seidel_level<is_black, without_leaves, with_intermediates> gs_space_level_intermediates(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell("Gauss-Seidel and residual", gs_space_level_intermediates,
      KOKKOS_LAMBDA(const CellIndex& iCell)
    {
      relax_and_residual_write_kernel<KernelMode::UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, lmesh, invsize2);
    });
  }
  else //if constexpr (KernelMode::MASKED_UNIFORM == kernel_mode)
  {
    IterationSpace_gauss_seidel_level<is_black, without_leaves, with_intermediates> gs_space_level_intermediates(iterationspace_levels, level, iter_space);
    foreach_cell.foreach_cell("Gauss-Seidel and residual", gs_space_level_intermediates,
      KOKKOS_LAMBDA(const CellIndex& iCell)
    {
      relax_and_residual_write_kernel<KernelMode::MASKED_UNIFORM, periodic_x, periodic_y, periodic_z, zero_initialise>(U, Ufulltree, iCell, lmesh, invsize2);
    });
  }
}

template<class Theory_impl>
template< KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z >
real_t Multigrid<Theory_impl>::gauss_seidel_black_and_residual_reduce(const level_t level, IterationSpace_levels& iterationspace_levels) 
{
  static_assert( (kernel_mode == KernelMode::UNIFORM) || (kernel_mode == KernelMode::AMR), "For GS + Residual, KernelMode must be UNIFORM or AMR");
  auto& U = pdata->U;
  auto& Ufulltree = pdata->Ufulltree;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const auto iter_space = Ufulltree.getShape();
  const uint32_t nocts1d = 1u << level;
  const real_t size_x = (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx);
  const real_t size_y = (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by);
  const real_t size_z = (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz);
  constexpr real_t one = 1;
  const Kokkos::Array<real_t, 3> invsize2 = {one/(size_x*size_x), one/(size_y*size_y), one/(size_z*size_z)};
  constexpr bool with_leaves = true;
  constexpr bool with_intermediates = true;
  constexpr bool without_leaves = false;
  constexpr bool without_intermediates = false;
  real_t residual_sqr(0);
  constexpr bool is_black = false;

  if (KernelMode::UNIFORM == kernel_mode)
  {
    IterationSpace_gauss_seidel_level<is_black, with_leaves, with_intermediates> gs_space_level(iterationspace_levels, level, iter_space);
    foreach_cell.reduce_cell("Gauss-Seidel and residual", gs_space_level,
      KOKKOS_LAMBDA(const CellIndex& iCell, real_t& update_residual_sqr)
    {
      const real_t tmp = relax_and_residual_reduce_kernel<KernelMode::UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, lmesh, invsize2);
      update_residual_sqr += tmp*tmp;
    }, Kokkos::Sum<real_t>(residual_sqr));
  }
  else //if constexpr (KernelMode::AMR == kernel_mode)
  {
    real_t residual_sqr_leaves(0), residual_sqr_inter(0);
    IterationSpace_gauss_seidel_level<is_black, with_leaves, without_intermediates> gs_space_level_leaves(iterationspace_levels, level, iter_space);
    foreach_cell.reduce_cell("Gauss-Seidel and residual", gs_space_level_leaves,
      KOKKOS_LAMBDA(const CellIndex& iCell, real_t& update_residual_sqr)
    {
      const real_t tmp = relax_and_residual_reduce_kernel<KernelMode::AMR, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, lmesh, invsize2);
      update_residual_sqr += tmp*tmp;
    }, Kokkos::Sum<real_t>(residual_sqr_leaves));
    IterationSpace_gauss_seidel_level<is_black, without_leaves, with_intermediates> gs_space_level_intermediates(iterationspace_levels, level, iter_space);
    foreach_cell.reduce_cell("Gauss-Seidel and residual", gs_space_level_intermediates,
      KOKKOS_LAMBDA(const CellIndex& iCell, real_t& update_residual_sqr)
    {
      const real_t tmp = relax_and_residual_reduce_kernel<KernelMode::UNIFORM, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, lmesh, invsize2);
      update_residual_sqr += tmp*tmp;
    }, Kokkos::Sum<real_t>(residual_sqr_inter));
    residual_sqr = residual_sqr_leaves + residual_sqr_inter;
  }
  return residual_sqr;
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
template< KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, int initialiser, typename Array1_t, typename Array2_t > 
KOKKOS_INLINE_FUNCTION
void Multigrid<Theory_impl>::relax_kernel(Array1_t& U, const Array2_t& Ufulltree, const ForeachCell::CellIndex& iCell, const LightOctree& lmesh, const Kokkos::Array<real_t, 3>& invsize2) 
{
  constexpr bool mask_filter = (KernelMode::MASKED_UNIFORM == kernel_mode);
  constexpr real_t w_relax(1.25);
  auto values = Ufulltree.at(iCell, Isolution, Irhs, Imask);
  const real_t mask = dyablo_tuple_get<2>(values);
  if (masked_cell<mask_filter>(mask)) return;

  real_t& solution = dyablo_tuple_get<0>(values);
  const real_t rhs = dyablo_tuple_get<1>(values);
  real_t solution_update(0), solution_diff(0);
  if constexpr (initialiser >= 0)
  {
    solution_update = update_kernel<kernel_mode, periodic_x, periodic_y, periodic_z, initialiser>(U, Ufulltree, iCell, rhs, invsize2, lmesh, mask);
    solution = w_relax * solution_update;
  }
  else 
  {
    solution_update = update_kernel<kernel_mode, periodic_x, periodic_y, periodic_z>(U, Ufulltree, iCell, rhs, invsize2, lmesh, mask);
    solution_diff = solution_update - solution;
    solution += w_relax * solution_diff;
  }
}

template<class Theory_impl>
template< KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, bool zero_initialise, typename Array1_t, typename Array2_t > 
KOKKOS_INLINE_FUNCTION
void Multigrid<Theory_impl>::relax_and_residual_write_kernel(Array1_t& U, const Array2_t& Ufulltree, const ForeachCell::CellIndex& iCell, const LightOctree& lmesh, const Kokkos::Array<real_t, 3>& invsize2) 
{
  constexpr bool mask_filter = (KernelMode::MASKED_UNIFORM == kernel_mode);
  constexpr real_t w_relax(1.25);

  auto values = Ufulltree.at(iCell, Isolution, Irhs, Iresidual, Imask);
  real_t& solution = dyablo_tuple_get<0>(values);
  const real_t rhs = dyablo_tuple_get<1>(values);
  real_t& residual = dyablo_tuple_get<2>(values);
  const real_t mask = dyablo_tuple_get<3>(values);
  if (masked_cell<mask_filter>(mask)) return;

  real_t solution_update(0);
  real_t neighbors(0), stencil_diag_coeff(0);

  const auto rx = stencil_kernel<kernel_mode, IX, periodic_x>(U, Ufulltree, iCell, lmesh, invsize2[IX], mask);
  neighbors += rx.off_diag;
  stencil_diag_coeff += rx.diag;
  const auto ry = stencil_kernel<kernel_mode, IY, periodic_y>(U, Ufulltree, iCell, lmesh, invsize2[IY], mask);
  neighbors += ry.off_diag;
  stencil_diag_coeff += ry.diag;
  const auto rz = stencil_kernel<kernel_mode, IZ, periodic_z>(U, Ufulltree, iCell, lmesh, invsize2[IZ], mask);
  neighbors += rz.off_diag;
  stencil_diag_coeff += rz.diag;
  
  solution_update =  (rhs - neighbors) / stencil_diag_coeff;
  if constexpr (zero_initialise)
  {
    solution = w_relax * solution_update;
  }
  else
  {
    const real_t solution_diff = solution_update - solution;
    solution += w_relax * solution_diff;
  }
  residual = rhs - (neighbors + stencil_diag_coeff*solution);
}

template<class Theory_impl>
template< KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, typename Array1_t, typename Array2_t > 
KOKKOS_INLINE_FUNCTION
real_t Multigrid<Theory_impl>::relax_and_residual_reduce_kernel(Array1_t& U, const Array2_t& Ufulltree, const ForeachCell::CellIndex& iCell, const LightOctree& lmesh, const Kokkos::Array<real_t, 3>& invsize2) 
{
  static_assert( (kernel_mode == KernelMode::UNIFORM) || (kernel_mode == KernelMode::AMR), "kernel mode must be UNIFORM or AMR to reduce residual");
  constexpr real_t w_relax(1.25);
  auto values = Ufulltree.at(iCell, Isolution, Irhs);
  real_t& solution = dyablo_tuple_get<0>(values);
  const real_t rhs = dyablo_tuple_get<1>(values);
  real_t solution_update(0), solution_diff(0);
  real_t neighbors(0), stencil_diag_coeff(0);

  const auto rx = stencil_kernel<kernel_mode, IX, periodic_x>(U, Ufulltree, iCell, lmesh, invsize2[IX]);
  neighbors += rx.off_diag;
  stencil_diag_coeff += rx.diag;
  const auto ry = stencil_kernel<kernel_mode, IY, periodic_y>(U, Ufulltree, iCell, lmesh, invsize2[IY]);
  neighbors += ry.off_diag;
  stencil_diag_coeff += ry.diag;
  const auto rz = stencil_kernel<kernel_mode, IZ, periodic_z>(U, Ufulltree, iCell, lmesh, invsize2[IZ]);
  neighbors += rz.off_diag;
  stencil_diag_coeff += rz.diag;

  solution_update = (rhs - neighbors) / stencil_diag_coeff;
  solution_diff = solution_update - solution;
  solution += w_relax * solution_diff;
  return rhs - (neighbors + stencil_diag_coeff*solution);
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
template <KernelMode kernel_mode, bool periodic_x, bool periodic_y, bool periodic_z, bool zero_neighbors, typename Array1_t, typename Array2_t>
KOKKOS_INLINE_FUNCTION
real_t Multigrid<Theory_impl>::update_kernel(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const real_t rhs, const Kokkos::Array<real_t, 3>& invsize2, const LightOctree& lmesh, const real_t mask) 
{
  real_t neighbors(0), stencil_diag_coeff(0);

  const auto rx = stencil_kernel<kernel_mode, IX, periodic_x>(U, Ufulltree, iCell, lmesh, invsize2[IX], mask);
  if constexpr (!zero_neighbors)
    neighbors += rx.off_diag;
  stencil_diag_coeff += rx.diag;
  const auto ry = stencil_kernel<kernel_mode, IY, periodic_y>(U, Ufulltree, iCell, lmesh, invsize2[IY], mask);
  if constexpr (!zero_neighbors)
    neighbors += ry.off_diag;
  stencil_diag_coeff += ry.diag;
  const auto rz = stencil_kernel<kernel_mode, IZ, periodic_z>(U, Ufulltree, iCell, lmesh, invsize2[IZ], mask);
  if constexpr (!zero_neighbors)
    neighbors += rz.off_diag;
  stencil_diag_coeff += rz.diag;

  if constexpr (zero_neighbors)
    return rhs / stencil_diag_coeff;
  else
    return (rhs - neighbors) / stencil_diag_coeff;
}

// Perform early return if zero neighbors
template <bool zero_neighbors>
KOKKOS_INLINE_FUNCTION
static bool apply_coefficients(const Kokkos::Array<real_t, 3>& coeff, real_t& f_L, real_t& f_C, real_t& f_R)
{
  f_C = coeff[1];
  if constexpr (!zero_neighbors)
  {
    f_L = coeff[0];
    f_R = coeff[2];
  }
  return zero_neighbors;
}

// TODO: ACUTALLY ENABLE STENCILROW
template<class Theory_impl>
template <KernelMode kernel_mode, ComponentIndex3D dir, bool periodic, bool zero_neighbors, typename Array1_t, typename Array2_t>
KOKKOS_INLINE_FUNCTION
StencilRow Multigrid<Theory_impl>::stencil_kernel(const Array1_t& U, const Array2_t& Ufulltree, const CellIndex& iCell, const LightOctree& lmesh, const real_t invsize2, const real_t mask) 
{
  static_assert(dir <= IZ, "dir should be IX, IY or IZ");
  constexpr auto BIGGER_CELL = CellIndex::Status::INVALID;
  constexpr int32_t dx = (dir==IX);
  constexpr int32_t dy = (dir==IY);
  constexpr int32_t dz = (dir==IZ);

  if constexpr ( (KernelMode::UNIFORM == kernel_mode) && periodic && zero_neighbors )
  {
    constexpr auto coeff = Theory_impl::uniform_stencil_coeff();
    return {real_t(0), coeff[1]*invsize2};
  }

  // iCell location, and directional quantities
  const uint32_t coord  = (dir == IX) ? iCell.i() : (dir == IY) ? iCell.j() : iCell.k();
  const uint32_t last_coord = (dir == IX) ? iCell.bx()-1 : (dir == IY) ? iCell.by()-1 : iCell.bz()-1;
  const uint32_t stride = (dir == IX) ? 1 : (dir == IY) ? iCell.bx() : iCell.bx()*iCell.by();
  const bool is_right = (coord == last_coord); // Rightmost cell
  const bool is_edge = (coord == 0) || is_right; // External cell
  const int32_t shift = is_right ? 1 : -1; // Shifts toward left, except for the rightmost cell, which shifts towards right. Useful so that neighbour iOcts are read at the same time

  // Get status of external neighbour
  CellIndex::Status status_ext = CellIndex::Status::LOCAL_TO_BLOCK;
  bool skip_ext(false); 
  if (is_edge)
  {
    // At the edge, neighbor is either boundary, bigger or same size
    bool is_boundary = false;
    if constexpr (!periodic) 
      is_boundary = lmesh.isBoundary(iCell.iOct(), shift*dx, shift*dy, shift*dz);

    if (is_boundary) 
    {
      status_ext = CellIndex::Status::BOUNDARY;
      skip_ext = true;
    }
    else if constexpr (kernel_mode == KernelMode::AMR)
    {
      ForeachCell::SearchMode_intermediates search_neighbor(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::INVALID);
      status_ext = iCell.getNeighborStatus(shift*dx, shift*dy, shift*dz, search_neighbor);
      skip_ext = (status_ext == BIGGER_CELL);
    }
    else // if constexpr (UNIFORM || MASKED_UNIFORM)
      status_ext = CellIndex::Status::SAME_SIZE;
  }

  // Get coefficients for Uniform (non-periodic) and AMR
  if constexpr ( zero_neighbors && 
                  ((kernel_mode == KernelMode::AMR) || (kernel_mode == KernelMode::UNIFORM && !periodic)))
  {
    const auto coeff = skip_ext ? Theory_impl::template nonuniform_stencil_coeff<true>() : Theory_impl::uniform_stencil_coeff();
    return {real_t(0), coeff[1]*invsize2};
  }

  // Get external neighbour iOct
  LightOctree::OctantIndex iOct_n;     
  if (!skip_ext)
  {
    iOct_n = is_edge ? lmesh.findNeighbor_intermediate(iCell.iOct(), shift*dx, shift*dy, shift*dz) : iCell.iOct();
    if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
    {
      skip_ext = is_edge ? !iOct_n.isIntermediate : false;
      if constexpr (zero_neighbors)
      if (skip_ext)
      {
        constexpr auto coeff = Theory_impl::template nonuniform_stencil_coeff<true>();
        return {real_t(0), coeff[1]*invsize2};
      }
    }
  }

  // Get external neighbour iCell at same level
  CellIndex iCell_ext; 
  if (!skip_ext)
  {
    const uint32_t iCell_same = is_edge ? iCell.iCell() - shift*stride*last_coord : iCell.iCell() - stride;
    iCell_ext = CellIndex{iOct_n, iCell_same, 0,0,0, iCell.bx(), iCell.by(), iCell.bz(), CellIndex::Status::SAME_SIZE};
  }
  // For AMR with bigger neighbor, get current iCell
  if constexpr (kernel_mode == KernelMode::AMR)
  if (status_ext == BIGGER_CELL)
    iCell_ext = iCell;

  // Get Internal neighbour iCell
  const CellIndex iCell_int{iCell.iOct(), iCell.iCell() - shift*stride, 0, 0, 0, iCell.bx(), iCell.by(), iCell.bz()};
  
  // Finalise: Load neighbour values
  if constexpr (kernel_mode == KernelMode::MASKED_UNIFORM)
  {
    if (!skip_ext)
    {
      const real_t neighbor_mask_L = Ufulltree.at(iCell_ext, Imask);
      const real_t neighbor_mask_R = Ufulltree.at(iCell_int, Imask);
      if (neighbor_mask_L > 0 && neighbor_mask_R > 0)
      {
        constexpr auto coeff = Theory_impl::uniform_stencil_coeff();
        if constexpr (zero_neighbors)
          return { real_t(0), coeff[1] * invsize2 };
        const real_t phi_L = Ufulltree.at(iCell_ext, Isolution);
        const real_t phi_R = Ufulltree.at(iCell_int, Isolution);
        return {(coeff[0]*phi_L + coeff[2]*phi_R)*invsize2, coeff[1]*invsize2};
      }
      else
      {
        const real_t a = (neighbor_mask_L > 0) ? 1 : mask / (mask - neighbor_mask_L);
        const real_t b = (neighbor_mask_R > 0) ? 1 : mask / (mask - neighbor_mask_R);
        const auto coeff = Theory_impl::asymmetric_stencil_coeff(a, b);
        if constexpr (zero_neighbors)
          return { real_t(0), coeff[1] * invsize2 };
        const real_t phi_L = (neighbor_mask_L > 0) ? Ufulltree.at(iCell_ext, Isolution) : 0;
        const real_t phi_R = (neighbor_mask_R > 0) ? Ufulltree.at(iCell_int, Isolution) : 0;
        return {(coeff[0]*phi_L + coeff[2]*phi_R)*invsize2, coeff[1]*invsize2};
      }
    }
    else
    {
      constexpr auto coeff = Theory_impl::template nonuniform_stencil_coeff<true>();
      const real_t phi_R = Ufulltree.at(iCell_int, Isolution);
      return {coeff[2]*phi_R*invsize2, coeff[1] * invsize2};
    }
  }
  else if constexpr (kernel_mode == KernelMode::UNIFORM)
  {
    const real_t phi_R = Ufulltree.at(iCell_int, Isolution);
    if constexpr (periodic)
    {
      constexpr auto coeff = Theory_impl::uniform_stencil_coeff();
      const real_t phi_L = Ufulltree.at(iCell_ext, Isolution);
      return {(coeff[0]*phi_L + coeff[2]*phi_R)*invsize2, coeff[1]*invsize2};
    }
    else
    {
      if (!skip_ext)
      {
        constexpr auto coeff = Theory_impl::uniform_stencil_coeff();
        const real_t phi_L = Ufulltree.at(iCell_ext, Isolution);
        return {(coeff[0]*phi_L + coeff[2]*phi_R)*invsize2, coeff[1]*invsize2};
      }
      else
      {
        constexpr auto coeff = Theory_impl::template nonuniform_stencil_coeff<true>();
        return {coeff[2]*phi_R*invsize2, coeff[1]*invsize2};
      }
    }
  }
  else if constexpr (kernel_mode == KernelMode::AMR)
  {
    constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};
    const real_t phi_R = Ufulltree.at(iCell_int, Isolution);
    if (!skip_ext)
    {
      constexpr auto coeff = Theory_impl::uniform_stencil_coeff();
      const real_t phi_L = Ufulltree.at(iCell_ext, Isolution);
      return {(coeff[0]*phi_L + coeff[2]*phi_R)*invsize2, coeff[1]*invsize2};
    }
    else
    {
      constexpr auto coeff = Theory_impl::template nonuniform_stencil_coeff<true>();
      real_t phi_L(0);
      if constexpr (periodic)
        phi_L = U.at(iCell_ext, IP[dir]); // Periodic case, non-uniform is due to bigger neighbor;
      else
      {
        if (status_ext == BIGGER_CELL)
          phi_L = U.at(iCell_ext, IP[dir]); // Non periodic: non-uniform is due to bigger neighbor or boundary;
      }
      return {(coeff[0]*phi_L + coeff[2]*phi_R)*invsize2, coeff[1]*invsize2};
    }
  }
}

template<class Theory_impl>
template <bool zero_neighbors, typename Array_t>
KOKKOS_INLINE_FUNCTION
void Multigrid<Theory_impl>::stencil_kernel_uniform(const Array_t& Ufulltree, const CellIndex& iCell_L, const CellIndex& iCell_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R) 
{
  const auto coeff = Theory_impl::uniform_stencil_coeff();
  f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
  if constexpr (zero_neighbors) return;
  phi_L = Ufulltree.at(iCell_L, Isolution);
  phi_R = Ufulltree.at(iCell_R, Isolution);
}

template<class Theory_impl>
template <bool zero_neighbors, typename Array_t>
KOKKOS_INLINE_FUNCTION
void Multigrid<Theory_impl>::stencil_kernel_masked_uniform(const Array_t& Ufulltree, const real_t mask, const CellIndex& iCell_L, const CellIndex& iCell_R, real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R) 
{
  real_t a(1), b(1);
  const real_t neighbor_mask_L = Ufulltree.at(iCell_L, Imask);
  const real_t neighbor_mask_R = Ufulltree.at(iCell_R, Imask);
  if (neighbor_mask_L <= 0) 
  {
    a = mask / (mask - neighbor_mask_L);
    if constexpr (!zero_neighbors)
      phi_L = 0;
  } //else if (neighbor_mask_L < 1) a = 1;  // First-order reconstruction 
  else 
  {
    a = 1;
    if constexpr (!zero_neighbors)
      phi_L = Ufulltree.at(iCell_L, Isolution);
  }
  if (neighbor_mask_R <= 0) 
  {
    b = mask / (mask - neighbor_mask_R);
    if constexpr (!zero_neighbors)
      phi_R = 0;
  } //else if (neighbor_mask_R < 1) b = 1;  // First-order reconstruction 
  else 
  {
    b = 1;
    if constexpr (!zero_neighbors)
      phi_R = Ufulltree.at(iCell_R, Isolution);
  }
  const auto coeff = Theory_impl::asymmetric_stencil_coeff(a, b);
  f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
}

} //namespace dyablo
