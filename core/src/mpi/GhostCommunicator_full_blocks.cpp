#include "GhostCommunicator_full_blocks.h"

#include <numeric>

#include "DyabloSession.hpp"
#include "foreach_cell/ForeachCell.h"
#include "utils/mpi/MpiBufferPool.h"
#include "user_data/FieldAccessor.h"

namespace dyablo {

struct GhostCommunicator_full_blocks_Pdata
{
  bool intermediates;
  MpiComm mpi_comm;

  std::vector<int>        local_iOct_counts; // number of iOcts to send to each process
  Kokkos::View<uint32_t*> local_iOcts;       // Octants to pack from local octants

  std::vector<int>        ghost_iOct_counts; // number of iOcts to recieve from each process
  Kokkos::View<uint32_t*> ghost_iOcts;       // index of ghosts to write to to unpack
};

namespace {

GhostCommunicator_full_blocks_Pdata init(const AMRmesh::GhostMap_t& gm, bool intermediates, const MpiComm& mpi_comm )
{
  uint32_t mpi_size = mpi_comm.MPI_Comm_size();

  // Exchange ghostmap sizes 
  auto& to_send = intermediates ? gm.to_send_intermediates : gm.to_send_leaves;
  std::vector<int> local_iOct_counts( mpi_size );
  {
    auto local_iOct_counts_host = Kokkos::create_mirror_view(to_send.send_sizes);
    Kokkos::deep_copy( local_iOct_counts_host, to_send.send_sizes );
    for( uint32_t i=0; i<mpi_size; i++ )
      local_iOct_counts[i] = local_iOct_counts_host(i);
  }
  std::vector<int> ghost_iOct_counts( mpi_size );
  mpi_comm.MPI_Alltoall(  local_iOct_counts.data(), 1, 
                          ghost_iOct_counts.data(), 1);
  uint32_t total_ghost_count = std::accumulate( ghost_iOct_counts.begin(), 
                                                ghost_iOct_counts.end(), 0 );

  Kokkos::View<uint32_t*> ghost_iOcts("ghostmap_ghost_iOcts", total_ghost_count);
  Kokkos::parallel_for( "GhostCommunicator_full_blocks::init_ghost_iOcts", total_ghost_count,
    KOKKOS_LAMBDA( uint32_t i )
  {
    ghost_iOcts(i) = i; // Full communicator writes to all ghosts
  });

  GhostCommunicator_full_blocks_Pdata pdata{
    .intermediates = intermediates, 
    .mpi_comm = mpi_comm,
    .local_iOct_counts = local_iOct_counts,
    .local_iOcts = to_send.send_iOcts,
    .ghost_iOct_counts = ghost_iOct_counts,
    .ghost_iOcts = ghost_iOcts,
  };

  return pdata;
}

template< typename CellArray_t >
void exchange_ghosts_aux( const GhostCommunicator_full_blocks::Pdata& pdata, const CellArray_t& U)
{
  using CellIndex = ForeachCell::CellIndex;

  MpiBufferPool& mpi_pool = DyabloSession::get_MpiBufferPool();

  uint32_t num_vars = U.nbFields(); // number of vars for each cell
  uint32_t bx=U.getShape().bx, by=U.getShape().by, bz=U.getShape().bz ; // Block size
  uint32_t nbCellsPerOct = bx*by*bz;
  
  bool intermediates = pdata.intermediates;

  // Pack
  Kokkos::View< real_t***, Kokkos::LayoutLeft > send_buffer;
  { 
    const Kokkos::View< uint32_t* >& local_iOct = pdata.local_iOcts;
    uint32_t total_iOct_send_count = local_iOct.size();

    send_buffer = mpi_pool.MPI_Alloc_view<Kokkos::View< real_t***, Kokkos::LayoutLeft >>( "exchange_ghosts::send_buffer", nbCellsPerOct, num_vars, total_iOct_send_count );

    Kokkos::parallel_for("exchange_ghosts::pack", total_iOct_send_count*nbCellsPerOct,
      KOKKOS_LAMBDA( uint32_t ipack )
    {
      uint32_t iCell = ipack%nbCellsPerOct;
      uint32_t iOct_packed = ipack/nbCellsPerOct;
      uint32_t iOct_local = local_iOct(iOct_packed);

      CellIndex iCell_packed(
        {.iOct=iOct_local, .isGhost=false, .isIntermediate=intermediates},
        iCell,
        bx, by, bz
      );
      
      for( uint32_t ivar=0; ivar<num_vars; ivar++ )
        send_buffer( iCell, ivar, iOct_packed ) = U.at_ivar(iCell_packed, ivar);
    });
  }
  
  // MPI comm
  Kokkos::View< real_t***, Kokkos::LayoutLeft > recv_buffer;
  {
    // Number of values to send are cell_count * num_vars 
    std::vector<int> send_sizes = pdata.local_iOct_counts;
    for( auto& v : send_sizes )
      v*=num_vars*nbCellsPerOct;
    std::vector<int> recv_sizes = pdata.ghost_iOct_counts;  
    for( auto& v : recv_sizes )
      v*=num_vars*nbCellsPerOct;

    uint32_t total_iOct_recv_count = pdata.ghost_iOcts.size();

    recv_buffer = mpi_pool.MPI_Alloc_view<Kokkos::View< real_t***, Kokkos::LayoutLeft >>( "exchange_ghosts::recv_buffer", nbCellsPerOct, num_vars, total_iOct_recv_count );
#ifdef MPI_IS_CUDA_AWARE 
    Kokkos::fence();
    pdata.mpi_comm.MPI_Alltoallv( send_buffer.data(), send_sizes.data(), recv_buffer.data(), recv_sizes.data() );
    Kokkos::fence();
#else
    {
      // /!\ GPU + non cuda-aware does not use the MPI buffer cache
      auto send_buffer_host = Kokkos::create_mirror_view(send_buffer);
      auto recv_buffer_host = Kokkos::create_mirror_view(recv_buffer);

      Kokkos::deep_copy(send_buffer_host, send_buffer);
      pdata.mpi_comm.MPI_Alltoallv( send_buffer_host.data(), send_sizes.data(), recv_buffer_host.data(), recv_sizes.data() );
      Kokkos::deep_copy(recv_buffer, recv_buffer_host);
    }  
#endif
  }

  mpi_pool.MPI_Free_view( send_buffer );
  
  // Unpack
  {
    const Kokkos::View< uint32_t* >& ghost_iOct = pdata.ghost_iOcts;
    uint32_t total_iOct_recv_count = ghost_iOct.size();
    
    Kokkos::parallel_for("exchange_ghosts::unpack", total_iOct_recv_count*nbCellsPerOct,
      KOKKOS_LAMBDA( uint32_t ipack )
    {
      uint32_t iCell = ipack%nbCellsPerOct;
      uint32_t iOct_packed = ipack/nbCellsPerOct;
      uint32_t iOct_ghost = ghost_iOct(iOct_packed);

      CellIndex iCell_ghost_local(
        {.iOct=iOct_ghost, .isGhost=true, .isIntermediate=intermediates},
        iCell,
        bx, by, bz
      );
      
      for( uint32_t ivar=0; ivar<num_vars; ivar++ )
        U.at_ivar(iCell_ghost_local, ivar) = recv_buffer( iCell, ivar, iOct_packed );
    });
  }

  mpi_pool.MPI_Free_view( recv_buffer );
}


template< typename CellArray_t >
void reduce_ghosts_aux( const GhostCommunicator_full_blocks::Pdata& pdata, const CellArray_t& U)
{
  // To reduce we send the ghosts that we're supposed to recieve in exchange ghosts

  using CellIndex = ForeachCell::CellIndex;

  MpiBufferPool& mpi_pool = DyabloSession::get_MpiBufferPool();

  uint32_t num_vars = U.nbFields(); // number of vars for each cell
  uint32_t bx=U.getShape().bx, by=U.getShape().by, bz=U.getShape().bz ; // Block size
  uint32_t nbCellsPerOct = bx*by*bz;
  
  bool intermediates = pdata.intermediates;

  // Pack
  Kokkos::View< real_t***, Kokkos::LayoutLeft > send_buffer;
  { 
    const Kokkos::View< uint32_t* >& ghost_iOct = pdata.ghost_iOcts;
    uint32_t total_iOct_send_count = ghost_iOct.size();

    send_buffer = mpi_pool.MPI_Alloc_view<Kokkos::View< real_t***, Kokkos::LayoutLeft >>( "reduce_ghosts::send_buffer", nbCellsPerOct, num_vars, total_iOct_send_count );

    Kokkos::parallel_for("reduce_ghosts::pack", total_iOct_send_count*nbCellsPerOct,
      KOKKOS_LAMBDA( uint32_t ipack )
    {
      uint32_t iCell = ipack%nbCellsPerOct;
      uint32_t iOct_packed = ipack/nbCellsPerOct;
      uint32_t iOct_ghost = ghost_iOct(iOct_packed);

      CellIndex iCell_ghost(
        {.iOct=iOct_ghost, .isGhost=true, .isIntermediate=intermediates},
        iCell,
        bx, by, bz
      );
      
      for( uint32_t ivar=0; ivar<num_vars; ivar++ )
        send_buffer( iCell, ivar, iOct_packed ) = U.at_ivar(iCell_ghost, ivar);
    });
  }

  // MPI comm
  Kokkos::View< real_t***, Kokkos::LayoutLeft > recv_buffer;
  {
    // Number of values to send are cell_count * num_vars 
    std::vector<int> send_sizes = pdata.ghost_iOct_counts;
    for( auto& v : send_sizes )
      v*=num_vars*nbCellsPerOct;
    std::vector<int> recv_sizes = pdata.local_iOct_counts;  
    for( auto& v : recv_sizes )
      v*=num_vars*nbCellsPerOct;

    uint32_t total_iOct_recv_count = pdata.local_iOcts.size();

    recv_buffer = mpi_pool.MPI_Alloc_view<Kokkos::View< real_t***, Kokkos::LayoutLeft >>( "reduce_ghosts::recv_buffer", nbCellsPerOct, num_vars, total_iOct_recv_count );
#ifdef MPI_IS_CUDA_AWARE 
    Kokkos::fence();
    pdata.mpi_comm.MPI_Alltoallv( send_buffer.data(), send_sizes.data(), recv_buffer.data(), recv_sizes.data() );
    Kokkos::fence();
#else
    {
      // /!\ GPU + non cuda-aware does not use the MPI buffer cache
      auto send_buffer_host = Kokkos::create_mirror_view(send_buffer);
      auto recv_buffer_host = Kokkos::create_mirror_view(recv_buffer);

      Kokkos::deep_copy(send_buffer_host, send_buffer);
      pdata.mpi_comm.MPI_Alltoallv( send_buffer_host.data(), send_sizes.data(), recv_buffer_host.data(), recv_sizes.data() );
      Kokkos::deep_copy(recv_buffer, recv_buffer_host);
    }  
#endif
  }

  mpi_pool.MPI_Free_view( send_buffer );

  // Unpack (reduce)
  { 
    const Kokkos::View< uint32_t* >& local_iOct = pdata.local_iOcts;
    uint32_t total_iOct_recv_count = local_iOct.size();

    Kokkos::parallel_for("reduce_ghosts::unpack", total_iOct_recv_count*nbCellsPerOct,
      KOKKOS_LAMBDA( uint32_t ipack )
    {
      uint32_t iCell = ipack%nbCellsPerOct;
      uint32_t iOct_packed = ipack/nbCellsPerOct;
      uint32_t iOct_local = local_iOct(iOct_packed);

      CellIndex iCell_packed(
        {.iOct=iOct_local, .isGhost=false, .isIntermediate=intermediates},
        iCell,
        bx, by, bz
      );
      
      for( uint32_t ivar=0; ivar<num_vars; ivar++ )
      {
        real_t& local = U.at_ivar(iCell_packed, ivar);
        real_t& ghost = recv_buffer( iCell, ivar, iOct_packed );
        Kokkos::atomic_add( &local, ghost );
      }
    });
  }

  mpi_pool.MPI_Free_view( recv_buffer );
}

// End of each rank's range in a list concatenated by rank (inclusive scan of counts)
Kokkos::View<uint32_t*> rank_ends( const std::vector<int>& counts )
{
  Kokkos::View<uint32_t*> res( "rank_ends", counts.size() );
  auto res_host = Kokkos::create_mirror_view( res );
  std::inclusive_scan( counts.begin(), counts.end(), res_host.data() );
  Kokkos::deep_copy( res, res_host );
  return res;
}

// Number of subset positions that fall in each rank's range of the full list
// subset_iOcts : positions in the full list, grouped by rank in rank order
std::vector<int> subset_counts( const std::vector<int>& counts_full, const Kokkos::View<uint32_t*>& subset_iOcts )
{
  int mpi_size = counts_full.size();

  // End of each rank's range in the full list
  Kokkos::View<uint32_t*> rank_end = rank_ends(counts_full);

  Kokkos::View<int*> counts("subset_counts::counts", mpi_size);
  Kokkos::parallel_for( "subset_counts", subset_iOcts.size(),
    KOKKOS_LAMBDA( uint32_t i )
  {
    auto rank_of = [&]( uint32_t pos )
    {
      DYABLO_ASSERT_KOKKOS_DEBUG( pos < rank_end(mpi_size-1), "subset_iOcts out of range" );
      int rank = 0;
      while( pos >= rank_end(rank) )
        rank++;
      return rank;
    };
    int rank = rank_of( subset_iOcts(i) );
    DYABLO_ASSERT_KOKKOS_DEBUG( i==0 || rank_of( subset_iOcts(i-1) ) <= rank, "subset_iOcts must be grouped by rank in rank order" );
    Kokkos::atomic_inc( &counts(rank) );
  });

  std::vector<int> counts_host( mpi_size );
  Kokkos::deep_copy( Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(counts_host.data(), mpi_size), counts );
  return counts_host;
}

// Gather full_iOcts at subset positions
Kokkos::View<uint32_t*> subset_gather( const Kokkos::View<uint32_t*>& full_iOcts, const Kokkos::View<uint32_t*>& subset_iOcts )
{
  std::string name = full_iOcts.label() + "::subset";
  Kokkos::View<uint32_t*> res( name, subset_iOcts.size() );
  Kokkos::parallel_for( name, subset_iOcts.size(),
    KOKKOS_LAMBDA( uint32_t i )
  {
    res(i) = full_iOcts( subset_iOcts(i) );
  });
  return res;
}

GhostCommunicator_full_blocks_Pdata init_subset_without_locals(
  const GhostCommunicator_full_blocks_Pdata& pdata_full, 
  Kokkos::View<uint32_t*> subset_iOcts_ghosts )
{
  auto& mpi_comm = pdata_full.mpi_comm;
  int mpi_size = mpi_comm.MPI_Comm_size();

  std::vector<int> ghost_iOct_counts = subset_counts( pdata_full.ghost_iOct_counts, subset_iOcts_ghosts );

  // Exchange sizes
  std::vector<int> local_iOct_counts( mpi_size );
  mpi_comm.MPI_Alltoall( ghost_iOct_counts.data(), 1,
                         local_iOct_counts.data(), 1 );

  // Requests : position of each subset ghost in its owner's block of the full ghost list,
  // which is also its position in the owner's block of local_iOcts for this rank
  uint32_t nb_ghosts = subset_iOcts_ghosts.size();
  Kokkos::View<uint32_t*> requests_send( "init_subset::requests_send", nb_ghosts );
  {
    Kokkos::View<uint32_t*> ghost_rank_end = rank_ends( pdata_full.ghost_iOct_counts );
    Kokkos::parallel_for( "init_subset::requests_send", nb_ghosts,
      KOKKOS_LAMBDA( uint32_t i )
    {
      uint32_t iGhost = subset_iOcts_ghosts(i);
      int rank = 0;
      while( iGhost >= ghost_rank_end(rank) )
        rank++;
      uint32_t ghost_rank_begin = rank==0 ? 0 : ghost_rank_end(rank-1);
      requests_send(i) = iGhost - ghost_rank_begin;
    });
  }

  // Receive requests from other ranks
  uint32_t nb_locals = std::accumulate( local_iOct_counts.begin(), local_iOct_counts.end(), 0 );
  Kokkos::View<uint32_t*> requests_recv( "init_subset::requests_recv", nb_locals );
#ifdef MPI_IS_CUDA_AWARE
  Kokkos::fence();
  mpi_comm.MPI_Alltoallv( requests_send.data(), ghost_iOct_counts.data(), 
                          requests_recv.data(), local_iOct_counts.data() );
  Kokkos::fence();
#else
  {
    auto requests_send_host = Kokkos::create_mirror_view( requests_send );
    auto requests_recv_host = Kokkos::create_mirror_view( requests_recv );
    Kokkos::deep_copy( requests_send_host, requests_send );
    mpi_comm.MPI_Alltoallv( requests_send_host.data(), ghost_iOct_counts.data(), 
                            requests_recv_host.data(), local_iOct_counts.data() );
    Kokkos::deep_copy( requests_recv, requests_recv_host );
  }
#endif

  // Convert requests to local octants
  Kokkos::View<uint32_t*> local_iOcts( "init_subset::local_iOcts", nb_locals );
  {
    Kokkos::View<uint32_t*> recv_rank_end = rank_ends( local_iOct_counts );
    Kokkos::View<uint32_t*> local_full_rank_end = rank_ends( pdata_full.local_iOct_counts );
    const Kokkos::View<uint32_t*>& local_iOcts_full = pdata_full.local_iOcts;
    Kokkos::parallel_for( "init_subset::local_iOcts", nb_locals,
      KOKKOS_LAMBDA( uint32_t i )
    {
      int rank = 0;
      while( i >= recv_rank_end(rank) )
        rank++;
      uint32_t local_full_rank_begin = rank==0 ? 0 : local_full_rank_end(rank-1);
      DYABLO_ASSERT_KOKKOS_DEBUG( local_full_rank_begin + requests_recv(i) < local_full_rank_end(rank), "init_subset : requested octant out of range" );
      local_iOcts(i) = local_iOcts_full( local_full_rank_begin + requests_recv(i) );
    });
  }

  return GhostCommunicator_full_blocks_Pdata{
    .intermediates     = pdata_full.intermediates,
    .mpi_comm          = mpi_comm,
    .local_iOct_counts = local_iOct_counts,
    .local_iOcts       = local_iOcts,
    .ghost_iOct_counts = ghost_iOct_counts,
    .ghost_iOcts       = subset_gather( pdata_full.ghost_iOcts, subset_iOcts_ghosts ),
  };
}

// subset_iOcts_locals must select the same local octants, in the same order, as init_subset_without_locals
// would deduce from the remote subset_iOcts_ghosts
GhostCommunicator_full_blocks_Pdata init_subset_with_locals(
  const GhostCommunicator_full_blocks_Pdata& pdata_full,
  Kokkos::View<uint32_t*> subset_iOcts_locals, /// positions of subset octants in local_iOcts_full
  Kokkos::View<uint32_t*> subset_iOcts_ghosts )
{
  GhostCommunicator_full_blocks_Pdata res{
    .intermediates     = pdata_full.intermediates,
    .mpi_comm          = pdata_full.mpi_comm,
    .local_iOct_counts = subset_counts( pdata_full.local_iOct_counts, subset_iOcts_locals ),
    .local_iOcts       = subset_gather( pdata_full.local_iOcts, subset_iOcts_locals ),
    .ghost_iOct_counts = subset_counts( pdata_full.ghost_iOct_counts, subset_iOcts_ghosts ),
    .ghost_iOcts       = subset_gather( pdata_full.ghost_iOcts, subset_iOcts_ghosts ),
  };

  // Check local octants against the ones deduced from MPI
  [[maybe_unused]] auto matches_deduced_locals = [&]()
  {
    GhostCommunicator_full_blocks_Pdata expected = init_subset_without_locals( pdata_full, subset_iOcts_ghosts );
    if( res.local_iOct_counts != expected.local_iOct_counts )
      return false;
    const Kokkos::View<uint32_t*>& res_local_iOcts = res.local_iOcts;
    const Kokkos::View<uint32_t*>& expected_local_iOcts = expected.local_iOcts;
    uint32_t nb_mismatch = 0;
    Kokkos::parallel_reduce( "init_subset_with_locals::check_locals", res_local_iOcts.size(),
      KOKKOS_LAMBDA( uint32_t i, uint32_t& nb_mismatch )
    {
      if( res_local_iOcts(i) != expected_local_iOcts(i) )
        nb_mismatch++;
    }, nb_mismatch );
    return nb_mismatch == 0;
  };
  DYABLO_ASSERT_HOST_DEBUG( matches_deduced_locals(), "init_subset_with_locals : subset_iOcts_locals don't match remote subset_iOcts_ghosts" );


  return res;
}

} // namespace

struct GhostCommunicator_full_blocks_OctSubset_Pdata
{
  GhostCommunicator_full_blocks_Pdata pdata_subset;
};

GhostCommunicator_full_blocks::GhostCommunicator_full_blocks( const AMRmesh& amr_mesh, const ForeachCell::CellArray_global_ghosted::Shape_t& /*shape*/, uint32_t /*ghost_count*/, bool intermediates, const MpiComm& mpi_comm )
: pdata( std::make_unique<Pdata>( init( *amr_mesh.getGhostMap(), intermediates, mpi_comm ) ) )
{}

GhostCommunicator_full_blocks::GhostCommunicator_full_blocks( const GhostCommunicator_full_blocks& o )
: GhostCommunicator_full_blocks( *(o.pdata) )
{}

GhostCommunicator_full_blocks::GhostCommunicator_full_blocks( const GhostCommunicator_full_blocks::Pdata& o )
: pdata( std::make_unique<Pdata>( o ) )
{}

GhostCommunicator_full_blocks::~GhostCommunicator_full_blocks()
{}

uint32_t GhostCommunicator_full_blocks::getNumGhosts() const
{
  return pdata->ghost_iOcts.size();
}

bool GhostCommunicator_full_blocks::has_intermediates() const
{
  return pdata->intermediates;
}

std::string GhostCommunicator_full_blocks::unique_name() const
{
  // Block shape and ghost_count are not used : full blocks are always exchanged
  return "GhostCommunicator_full_blocks(intermediates=" + std::to_string(pdata->intermediates) + ")";
}

Kokkos::View<uint32_t*> GhostCommunicator_full_blocks::iOcts_send() const
{
  return pdata->local_iOcts;
}

void GhostCommunicator_full_blocks::exchange_ghosts( const UserData::FieldAccessor& U) const
{
  DYABLO_ASSERT_HOST_RELEASE( !this->has_intermediates(), "Trying to exchange intermediates with FieldAccessor without intermediates" );
  exchange_ghosts_aux(*pdata, U);
}

void GhostCommunicator_full_blocks::exchange_ghosts( const UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT>& U) const
{
  DYABLO_ASSERT_HOST_RELEASE( !this->has_intermediates(), "Trying to exchange intermediates with FieldAccessor without intermediates" );
  exchange_ghosts_aux(*pdata, U);
}

void GhostCommunicator_full_blocks::exchange_ghosts( const UserData::FieldAccessor_fulltree& U) const
{
  exchange_ghosts_aux(*pdata, U);
}

void GhostCommunicator_full_blocks::exchange_ghosts( const UserData::FieldAccessor_fulltree_impl<DYNAMIC_FIELD_COUNT>& U) const
{
  exchange_ghosts_aux(*pdata, U);
}

void GhostCommunicator_full_blocks::reduce_ghosts( UserData::FieldAccessor& U) const
{
  DYABLO_ASSERT_HOST_RELEASE( !this->has_intermediates(), "Trying to exchange intermediates with FieldAccessor without intermediates" );
  reduce_ghosts_aux(*pdata, U);
}

void GhostCommunicator_full_blocks::reduce_ghosts( UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT>& U) const
{
  DYABLO_ASSERT_HOST_RELEASE( !this->has_intermediates(), "Trying to exchange intermediates with FieldAccessor without intermediates" );
  reduce_ghosts_aux(*pdata, U);
}

void GhostCommunicator_full_blocks::reduce_ghosts( UserData::FieldAccessor_fulltree& U) const
{
  reduce_ghosts_aux(*pdata, U);
}

void GhostCommunicator_full_blocks::reduce_ghosts( UserData::FieldAccessor_fulltree_impl<DYNAMIC_FIELD_COUNT>& U) const
{
  reduce_ghosts_aux(*pdata, U);
}

GhostCommunicator_full_blocks_OctSubset::GhostCommunicator_full_blocks_OctSubset( const GhostCommunicator_full_blocks_OctSubset& o )
: pdata( std::make_unique<Pdata>(*o.pdata) )
{}

GhostCommunicator_full_blocks_OctSubset::GhostCommunicator_full_blocks_OctSubset( const GhostCommunicator_full_blocks& comm_full, Kokkos::View<uint32_t*> subset_iOcts_recv )
: pdata( std::make_unique<Pdata>( Pdata{ init_subset_without_locals(*comm_full.pdata, subset_iOcts_recv) } ) )
{}

GhostCommunicator_full_blocks_OctSubset::GhostCommunicator_full_blocks_OctSubset( const GhostCommunicator_full_blocks& comm_full, Kokkos::View<uint32_t*> subset_iOcts_send, Kokkos::View<uint32_t*> subset_iOcts_recv)
: pdata( std::make_unique<Pdata>( Pdata{ init_subset_with_locals(*comm_full.pdata, subset_iOcts_send, subset_iOcts_recv) } ) )
{}

GhostCommunicator_full_blocks_OctSubset::~GhostCommunicator_full_blocks_OctSubset()
{}

void GhostCommunicator_full_blocks::exchange_ghosts_subset( const UserData::FieldAccessor& U, const OctSubset& subset ) const
{
  DYABLO_ASSERT_HOST_RELEASE( !this->has_intermediates(), "Trying to exchange intermediates with FieldAccessor without intermediates" );
  exchange_ghosts_aux(subset.pdata->pdata_subset, U);
}

void GhostCommunicator_full_blocks::exchange_ghosts_subset( const UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT>& U, const OctSubset& subset ) const
{
  DYABLO_ASSERT_HOST_RELEASE( !this->has_intermediates(), "Trying to exchange intermediates with FieldAccessor without intermediates" );
  exchange_ghosts_aux(subset.pdata->pdata_subset, U);
}

void GhostCommunicator_full_blocks::exchange_ghosts_subset( const UserData::FieldAccessor_fulltree& U, const OctSubset& subset ) const
{
  exchange_ghosts_aux(subset.pdata->pdata_subset, U);
}

void GhostCommunicator_full_blocks::exchange_ghosts_subset( const UserData::FieldAccessor_fulltree_impl<DYNAMIC_FIELD_COUNT>& U, const OctSubset& subset ) const
{
  exchange_ghosts_aux(subset.pdata->pdata_subset, U);
}

void GhostCommunicator_full_blocks::reduce_ghosts_subset( UserData::FieldAccessor& U, const OctSubset& subset ) const
{
  DYABLO_ASSERT_HOST_RELEASE( !this->has_intermediates(), "Trying to exchange intermediates with FieldAccessor without intermediates" );
  reduce_ghosts_aux(subset.pdata->pdata_subset, U);
}

void GhostCommunicator_full_blocks::reduce_ghosts_subset( UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT>& U, const OctSubset& subset ) const
{
  DYABLO_ASSERT_HOST_RELEASE( !this->has_intermediates(), "Trying to exchange intermediates with FieldAccessor without intermediates" );
  reduce_ghosts_aux(subset.pdata->pdata_subset, U);
}

void GhostCommunicator_full_blocks::reduce_ghosts_subset( UserData::FieldAccessor_fulltree& U, const OctSubset& subset ) const
{
  reduce_ghosts_aux(subset.pdata->pdata_subset, U);
}

void GhostCommunicator_full_blocks::reduce_ghosts_subset( UserData::FieldAccessor_fulltree_impl<DYNAMIC_FIELD_COUNT>& U, const OctSubset& subset ) const
{
  reduce_ghosts_aux(subset.pdata->pdata_subset, U);
}

} // namespace dyablo