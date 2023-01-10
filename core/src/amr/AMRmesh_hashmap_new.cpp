#include "amr/AMRmesh_hashmap_new.h"

#include <Kokkos_UnorderedMap.hpp>
#include "morton_utils.h"
#include "mpi/GhostCommunicator.h"
#include "amr/LightOctree_hashmap.h"

namespace dyablo {

using markers_t = Kokkos::View<int*, AMRmesh_hashmap_new::Storage_t::MemorySpace>;

struct AMRmesh_hashmap_new::PData{
  markers_t markers;
  int level_min, level_max;
  GhostMap_t ghostmap;
  
  bool distibuted_mesh = false; // true if load_balance have already been called at least once
};

AMRmesh_hashmap_new::AMRmesh_hashmap_new( int dim, int balance_codim, 
                      const std::array<bool,3>& periodic, 
                      uint8_t level_min, uint8_t level_max,
                      const MpiComm& mpi_comm)
: storage( dim, (mpi_comm.MPI_Comm_rank()==0)?1:0, 0 ),
  periodic({periodic[IX], periodic[IY], periodic[IZ]}),
  mpi_comm(mpi_comm),
  total_num_octs(1), first_local_oct(0),
  pdata(std::make_unique<PData>(PData{
    markers_t( "AMRmesh_hashmap_new::markers", 1 ),
    level_min, level_max,
    GhostMap_t{
      Kokkos::View<uint32_t*>("AMRmesh_hashmap_new::ghostmap::send_sizes", mpi_comm.MPI_Comm_size()),
      Kokkos::View<uint32_t*>("AMRmesh_hashmap_new::ghostmap::send_iOcts", 0)
    }
  }))
{}

AMRmesh_hashmap_new::~AMRmesh_hashmap_new()
{}

const AMRmesh_hashmap_new::GhostMap_t& AMRmesh_hashmap_new::getGhostMap() const
{
  return pdata->ghostmap;
}

void AMRmesh_hashmap_new::adaptGlobalRefine()
{
  assert(!pdata->distibuted_mesh); // No GlobalRefine after first load balancing

  int ndim = getDim();
  int nbSubocts = 4*(ndim-1);
  oct_index_t old_nbOcts = getNumOctants();
  oct_index_t new_nbOcts = old_nbOcts*nbSubocts;

  Storage_t& old_storage = this->storage;
  LightOctree_storage<> old_storage_device( old_storage );
  LightOctree_storage<> new_storage_device( ndim, new_nbOcts, 0 );

  Kokkos::parallel_for( "AMRmesh_hashmap_new::adaptGlobalRefine", 
    old_nbOcts,
    KOKKOS_LAMBDA( oct_index_t iOct_old )
  {
    auto logical_coord = old_storage_device.get_logical_coords( {iOct_old, false} );
    level_t level_old = old_storage_device.getLevel( {iOct_old, false} );

    for(int dz=0; dz<(ndim-1); dz++)
      for(int dy=0; dy<2; dy++)
        for(int dx=0; dx<2; dx++)
        {
          // Compute iOct_new for suboctant using morton order
          oct_index_t iOct_new = iOct_old*nbSubocts + dx + 2*dy + 4*dz;
          logical_coord_t ix = 2*logical_coord[IX] + dx;
          logical_coord_t iy = 2*logical_coord[IY] + dy;
          logical_coord_t iz = 2*logical_coord[IZ] + dz;
          level_t level = level_old + 1;
          new_storage_device.set( {iOct_new, false}, ix, iy, iz, level );
        }
  });

  total_num_octs = total_num_octs*nbSubocts;
  old_storage = new_storage_device;
  pdata->markers = markers_t("AMRmesh_hashmap_new::markers", new_nbOcts);
}

void AMRmesh_hashmap_new::setMarker(uint32_t iOct, int marker)
{
  pdata->markers(iOct) = marker;
}

namespace{

using morton_t = uint64_t;
using level_t = AMRmesh_hashmap_new::level_t;
using oct_index_t = AMRmesh_hashmap_new::oct_index_t;
using logical_coord_t = AMRmesh_hashmap_new::logical_coord_t;

KOKKOS_INLINE_FUNCTION
morton_t shift_level( const morton_t& m, int level_diff )
{
  if( level_diff >= 0 )
    return m << 3*level_diff;
  else
    return m >> -3*level_diff;
}

template <typename MemorySpace_t>
KOKKOS_INLINE_FUNCTION
morton_t compute_morton( const LightOctree_storage<MemorySpace_t>& octs, const AMRmesh_hashmap_new::oct_index_t& iOct_local, AMRmesh_hashmap_new::level_t target_level)
{
  auto pos = octs.get_logical_coords({iOct_local, false});
  AMRmesh_hashmap_new::level_t level = octs.getLevel({iOct_local, false});
  morton_t m = compute_morton_key( pos[IX], pos[IY], pos[IZ] );
  return shift_level( m, target_level-level );
}

// get first iOct_local with morton(iOct_local) >= morton
AMRmesh_hashmap_new::oct_index_t lower_bound_morton( const AMRmesh_hashmap_new::Storage_t& octs, morton_t morton, AMRmesh_hashmap_new::level_t target_level )
{
  using oct_index_t = AMRmesh_hashmap_new::oct_index_t;
  oct_index_t nbOcts = octs.getNumOctants();

  oct_index_t begin = 0;
  oct_index_t end = nbOcts-1;
  while( begin < end )
  {
    oct_index_t pivot = begin + (end-begin)/2;
    morton_t morton_pivot = compute_morton(octs, pivot, target_level);
    if( morton_pivot == morton )
      return pivot;
    else if( morton_pivot < morton )
      begin = pivot+1;
    else //if( morton_pivot > morton )
      end = pivot;
  }
  return begin;
}

struct NeighborPair
{
  oct_index_t iOct_local;
  int rank_neighbor;
};

AMRmesh_hashmap_new::GhostMap_t discover_ghosts(
  const AMRmesh_hashmap_new::Storage_t& octs_host,
  const std::vector<morton_t>& morton_intervals_,
  level_t level_max, 
  const Kokkos::Array<bool,3>& periodic,
  const MpiComm& mpi_comm)
{
  int mpi_rank = mpi_comm.MPI_Comm_rank();
  int mpi_size = mpi_comm.MPI_Comm_size();
  int ndim = octs_host.getNdim();

  LightOctree_storage<> storage_device = octs_host;

  // Copy morton_intervals to device
  Kokkos::View<morton_t*> morton_intervals_device("discover_ghosts::morton_intervals", morton_intervals_.size());
  {
    auto morton_intervals_host = Kokkos::create_mirror_view( morton_intervals_device  );
    std::copy( morton_intervals_.begin(), morton_intervals_.end(), morton_intervals_host.data() );
    Kokkos::deep_copy( morton_intervals_device, morton_intervals_host );
  }
  
  
  size_t neighbor_count_guess = storage_device.getNumOctants();
  Kokkos::UnorderedMap< NeighborPair, void > neighborMap( neighbor_count_guess );

  // Storage must be allocated before launching the kernel, 
  // but we don't know the number of ghosts to send :
  // When insert fails, we reallocate and restart from the first failed insert
  oct_index_t first_fail = 0;
  while( first_fail < storage_device.getNumOctants() )
  {
    oct_index_t iter_start = first_fail;
    first_fail = storage_device.getNumOctants();
    Kokkos::parallel_reduce( "discover_ghosts", 
      Kokkos::RangePolicy<>( iter_start, storage_device.getNumOctants()),
      KOKKOS_LAMBDA( oct_index_t iOct, oct_index_t& first_fail_local )
    {
      auto compute_morton = [&]( const Kokkos::Array<logical_coord_t, 3>& pos, level_t level )
      { 
        morton_t morton = compute_morton_key( pos[IX], pos[IY], pos[IZ] );
        morton = shift_level( morton, level_max-level );
        return morton;
      };

      auto find_rank = [&]( morton_t morton )
      { 
        // upper_bound : first verifying value > morton
        int rank;
        {
          int begin = 0;
          int end = mpi_size;
          while( begin < end )
          {
            int pivot = begin + (end-begin)/2;
            morton_t morton_pivot = morton_intervals_device(pivot);
            if( morton_pivot <= morton )
              begin = pivot+1;
            else //if( morton_pivot > morton )
              end = pivot;
          }
          // Just before the upper bound
          rank=begin-1;
        }
        assert( rank<mpi_size );
        assert( morton_intervals_device(rank) <= morton);
        assert( morton_intervals_device(rank+1) > morton);
        return rank;
      };

      // Register current octant as ghost for neighbor_rank
      auto register_neighbor = [&]( int neighbor_rank )
      {
        if(neighbor_rank != mpi_rank)
        {
          auto insert_result = neighborMap.insert( NeighborPair{iOct, neighbor_rank } );
          if( insert_result.failed() )
            first_fail_local = first_fail_local < iOct ? first_fail_local : iOct;
        }
      };

      Kokkos::Array<logical_coord_t, 3> pos = storage_device.get_logical_coords( {iOct, false} );
      level_t level = storage_device.getLevel( {iOct, false} );

      assert(find_rank(compute_morton(pos, level)) == mpi_rank);

      logical_coord_t max_i = storage_device.cell_count(level);
      int dz_max = (ndim == 2)? 0:1;
      for( int dz=-dz_max; dz<=dz_max; dz++ )
      for( int dy=-1; dy<=1; dy++ )
      for( int dx=-1; dx<=1; dx++ )
      if(   (dx!=0 || dy!=0 || dz!=0)
          && (periodic[IX] || ( 0<=pos[IX]+dx && pos[IX]+dx<max_i ))
          && (periodic[IY] || ( 0<=pos[IY]+dy && pos[IY]+dy<max_i ))
          && (periodic[IZ] || ( 0<=pos[IZ]+dz && pos[IZ]+dz<max_i )) )
      {
        Kokkos::Array<logical_coord_t, 3> pos_n{
          (pos[IX]+dx+max_i)%max_i, 
          (pos[IY]+dy+max_i)%max_i, 
          (pos[IZ]+dz+max_i)%max_i
        };
        morton_t morton_n = compute_morton( pos_n, level );
        int neighbor_rank = find_rank( morton_n );

        // Verify that the whole same-size virtual neighbor is owned by neighbor_rank
        // i.e : last suboctant of same-size neighbor is owned by the same MPI
        // TODO : get morton of last neighbor to filter even more
        morton_t morton_next = shift_level(morton_n, level-level_max) + 1;
                morton_next = shift_level(morton_next, level_max-level);
        if( level<level_max && morton_next < morton_intervals_device(neighbor_rank+1) )
        {// Neighbors are owned by only one MPI
          register_neighbor(neighbor_rank);
        }
        else
        {// Neighbors may be scattered between multiple MPIs  
          
          // Apply offset to get smaller origin neighbor
          Kokkos::Array<logical_coord_t, 3> pos_n_smaller_origin{
            (pos_n[IX] << 1) + (dx == -1), // add one level + right half of suboctant if left of original cell
            (pos_n[IY] << 1) + (dy == -1),
            (pos_n[IZ] << 1) + (dz == -1),
          };

          // Iterate over neighbor suboctants
          int sx_max = (dx==0); // constrained to the same plane as origin if offset in this direction
          int sy_max = (dy==0);
          int sz_max = (ndim==2) ? 0 : (dz==0);
          for( int16_t sz=0; sz<=sz_max; sz++ )
          for( int16_t sy=0; sy<=sy_max; sy++ )
          for( int16_t sx=0; sx<=sx_max; sx++ )
          {
            Kokkos::Array<logical_coord_t, 3> pos_n_smaller{
              pos_n_smaller_origin[IX] + sx,
              pos_n_smaller_origin[IY] + sy,
              pos_n_smaller_origin[IZ] + sz,
            };
            morton_t m_suboctant = compute_morton( pos_n_smaller, level+1 );
            int neighbor_rank = find_rank(m_suboctant);
            register_neighbor(neighbor_rank);
          }
        }
      }
    }, Kokkos::Min<oct_index_t>(first_fail) ); 
  
    // first_fail should be std::numeric_limit<oct_index_t>::max() if every insert succeeded
    if( first_fail < storage_device.getNumOctants() )
    {
      std::cout << "Ghost storage too small : rehash" << std::endl;
      neighbor_count_guess *= 2;
      neighborMap.rehash( neighbor_count_guess );
      std::cout << "Restart from iOct " << first_fail << std::endl;
    }
  }

  // Copy content of neighborMap to result variable
  AMRmesh_hashmap_new::GhostMap_t to_send{};
  {
    // Compute number of neighbors to send to each other rank
    Kokkos::View<oct_index_t*> to_send_count_device("discover_ghosts::to_send_count", mpi_size);
    Kokkos::parallel_for( "discover_ghosts::count_neighbors", neighborMap.capacity(),
      KOKKOS_LAMBDA( uint32_t i )
    {
      if( neighborMap.valid_at(i) )
      {
        const NeighborPair& p = neighborMap.key_at(i);
        Kokkos::atomic_increment( &to_send_count_device(p.rank_neighbor) );
      }
    });

    to_send.send_sizes = to_send_count_device;

    // Compute offsets marking beginning of each process in a single contiguous list of neighbors
    Kokkos::View<oct_index_t*> to_send_offset_device("discover_ghosts::to_send_offset", mpi_size);
    oct_index_t to_send_count_total = 0; // Total number of neighbor octants
    Kokkos::parallel_scan( "discover_ghosts::compute_offsets", mpi_size,
      KOKKOS_LAMBDA( int rank, oct_index_t& offset_local, bool final )
    {
      if(final)
        to_send_offset_device(rank) = offset_local;
      offset_local += to_send_count_device(rank);
    }, to_send_count_total);
    
    // Fill to_send_device with neighbors to send to other ranks
    Kokkos::View<oct_index_t*> to_send_device("discover_ghosts::to_send", to_send_count_total);
    Kokkos::parallel_for( "fill_neighbors", neighborMap.capacity(),
      KOKKOS_LAMBDA( uint32_t i )
    {
      if( neighborMap.valid_at(i) )
      {
        const NeighborPair& p = neighborMap.key_at(i);
        oct_index_t offset = Kokkos::atomic_fetch_add( &to_send_offset_device(p.rank_neighbor), 1 );
        to_send_device( offset ) = p.iOct_local;
      }
    });

    to_send.send_iOcts = to_send_device;
  }

  return to_send;  
}

} // namespace

AMRmesh_hashmap_new::GhostMap_t AMRmesh_hashmap_new::loadBalance(level_t level)
{
    int ndim = storage.getNdim();
    int mpi_rank = this->getMpiComm().MPI_Comm_rank();
    int mpi_size = this->getMpiComm().MPI_Comm_size();
    level_t level_max = pdata->level_max;

    std::vector<morton_t> new_morton_intervals(mpi_size+1);    
    // Get evenly distributed initial intervals and gather mortons
    {
      int nb_mortons = 0;
      global_oct_index_t iOct_begin = this->getGlobalIdx( 0 );
      global_oct_index_t iOct_end = this->getGlobalIdx( this->getNumOctants() );
      for(int i=0; i<mpi_size; i++)
      {
          global_oct_index_t idx = (this->getGlobalNumOctants()*i)/mpi_size ;
          // For each ixd inside old domain, compute morton
          // and fill morton_intervals for this rank
          if( iOct_begin <= idx && idx < iOct_end )
          {
              new_morton_intervals[i] = compute_morton( storage, idx-iOct_begin, level_max );
              nb_mortons++;
          }
      }   

      // allgather morton_intervals
      mpi_comm.MPI_Allgatherv_inplace( new_morton_intervals.data(), nb_mortons );
      new_morton_intervals[0] = 0;
      new_morton_intervals[mpi_size] = std::numeric_limits<morton_t>::max();
      {
        for(int rank=1; rank<mpi_size; rank++)
        {
            morton_t new_morton_begin_rank;
            int adjusted_level = level+1;
            do // Adapt `level` to avoid getting empty processes
            {
              adjusted_level --;
              // Truncate suboctants to keep `adjusted_level` levels of suboctants compact
              new_morton_begin_rank = (new_morton_intervals[rank] >> (3*adjusted_level)) << (3*adjusted_level);
              // Ensure that no process is empty by adjusting `levels` so new_morton_intervals is strictly increasing
            } while( adjusted_level>0 && new_morton_begin_rank <= new_morton_intervals[rank-1] );
            if( adjusted_level != level )
              std::cout << "WARNING : Could not ensure " << level << " levels coherency for rank " << rank << " (would be empty) used " << adjusted_level << " levels instead" << std::endl;
            new_morton_intervals[rank] = new_morton_begin_rank;
        }
      }
      assert(new_morton_intervals[mpi_rank] < new_morton_intervals[mpi_rank+1] ); // Process would be empty
    }

    std::cout << "Rank " << mpi_rank << ": new morton interval [" << new_morton_intervals[mpi_rank] << ", " << new_morton_intervals[mpi_rank+1] << "[" << std::endl;

    // Compute `new_oct_intervals` corresponding to `morton_intervals`
    std::vector<global_oct_index_t> new_oct_intervals(mpi_size+1); // First global index for rank i
    {
        morton_t old_morton_interval_begin, old_morton_interval_end;
        {
          if( storage.getNumOctants() != 0 )
            old_morton_interval_begin = compute_morton( storage, 0, level_max );
          else
            old_morton_interval_begin = 0;
          std::vector<morton_t> old_morton_intervals(mpi_size+1);
          // TODO maybe just send to mpi_rank-1 ?
          mpi_comm.MPI_Allgather( &old_morton_interval_begin, old_morton_intervals.data(), 1);
          old_morton_intervals[mpi_size] = std::numeric_limits<morton_t>::max();
          for(int rank=mpi_size-1; rank>0; rank--)
            if( old_morton_intervals[rank] == 0 )
              old_morton_intervals[rank] = old_morton_intervals[rank+1];
          old_morton_interval_begin = old_morton_intervals[mpi_rank];
          old_morton_interval_end = old_morton_intervals[mpi_rank+1];
        }            

        std::cout << "Rank " << mpi_rank << ": old morton interval [" << old_morton_interval_begin << ", " << old_morton_interval_end << "[" << std::endl;

        int nb_local_pivots=0;
        for(int rank=0; rank<mpi_size; rank++)
        {
            if( old_morton_interval_begin <= new_morton_intervals[rank] && new_morton_intervals[rank] < old_morton_interval_end ) // Determine if pivot is inside of local process
            {
                // find first local octant with morton >= morton_interval[rank]
                oct_index_t pivot = lower_bound_morton( storage, new_morton_intervals[rank], level_max );
                nb_local_pivots++;
                new_oct_intervals[rank] = this->getGlobalIdx(pivot);
            }
        }

        mpi_comm.MPI_Allgatherv_inplace( new_oct_intervals.data(), nb_local_pivots );
        new_oct_intervals[mpi_size] = this->getGlobalNumOctants();

    }
    std::cout << "Rank " << mpi_rank << ": iOct interval [" << new_oct_intervals[mpi_rank] << ", " << new_oct_intervals[mpi_rank+1] << "[" << std::endl;
    assert( new_oct_intervals[mpi_rank] <= new_oct_intervals[mpi_rank+1] );

    // List octants to exchange
    GhostMap_t res;
    {
      res.send_sizes = Kokkos::View<uint32_t*>( "Loadbalance::send_sizes", mpi_size );
      res.send_iOcts = Kokkos::View<uint32_t*>( "Loadbalance::send_iOct", this->getNumOctants() );

      // Fill send_iOcts with octant index (all ocatnts are sent)
      Kokkos::parallel_for( "Loadbalance::create_send_iOct", this->getNumOctants(),
        KOKKOS_LAMBDA( uint32_t iOct )
      {
        res.send_iOcts(iOct) = iOct;
      });

      // Fill send_sizes with sizes determined according to new morton intervals
      auto send_sizes_host = Kokkos::create_mirror_view(res.send_sizes);
      for( int rank=0; rank<mpi_size; rank++ )
      {
        // intersection between local and remote ranks
        global_oct_index_t global_local_begin = this->getGlobalIdx(0);
        global_oct_index_t global_local_end = this->getGlobalIdx(this->getNumOctants()) ;
        global_oct_index_t global_intersect_begin = std::max( new_oct_intervals[rank],   global_local_begin );
        global_oct_index_t global_intersect_end   = std::min( new_oct_intervals[rank+1], global_local_end  );
        
        if( global_intersect_end > global_intersect_begin )
          send_sizes_host( rank ) = global_intersect_end - global_intersect_begin;      
      }
      Kokkos::deep_copy(res.send_sizes, send_sizes_host);
    }

    // Exchange octs that changed domain 
    oct_index_t new_nbOcts = new_oct_intervals[mpi_rank+1]-new_oct_intervals[mpi_rank];
    LightOctree_storage<> new_storage_device(this->getDim(), new_nbOcts, 0);
    {
      // Use storage on device to perform remaining operations
      LightOctree_storage<> old_storage_device = storage;

      GhostCommunicator_kokkos loadbalance_communicator( res.send_sizes, res.send_iOcts );
      loadbalance_communicator.exchange_ghosts<0>( old_storage_device.oct_data, new_storage_device.oct_data );

      assert( new_storage_device.oct_data.extent(0) == new_nbOcts );
    }

    // update misc metadata
    this->first_local_oct = new_oct_intervals[mpi_rank];
    pdata->distibuted_mesh = true;   

    pdata->ghostmap = discover_ghosts(new_storage_device, new_morton_intervals, level_max, this->periodic, mpi_comm);

    // Raw view for ghosts
    GhostCommunicator_kokkos ghost_comm( pdata->ghostmap.send_sizes,  pdata->ghostmap.send_iOcts );
    oct_index_t new_nbGhosts = ghost_comm.getNumGhosts();
    LightOctree_storage<> new_storage_device_ghosts( ndim, 0, new_nbGhosts );   
    ghost_comm.exchange_ghosts<0>( new_storage_device.oct_data, new_storage_device_ghosts.oct_data );
    {
      int ndim = new_storage_device.getNdim();

      // We need to go through a temporary device storage because
      // subviews are non-contiguous and deep_copy is only supported in same memory space
      LightOctree_storage<> storage_device(ndim, new_nbOcts, new_nbGhosts );
      Kokkos::deep_copy( storage_device.getLocalSubview(), new_storage_device.getLocalSubview() );
      Kokkos::deep_copy( storage_device.getGhostSubview(), new_storage_device_ghosts.getGhostSubview() );

      // Reallocate storage with new size
      Storage_t& this_storage = this->storage;
      this_storage = storage_device;
    }

    pdata->markers = markers_t("markers", this->getNumOctants());

    // Print new domain decomposition
    // TODO clean raw console outputs?
    if( new_nbOcts != 0 )
    {
      std::cout << "Rank " << mpi_rank << ": actual morton interval [" << compute_morton( storage, 0, level_max) << ", " << compute_morton( storage,  getNumOctants()-1, level_max) << "]" << std::endl;
      assert( compute_morton( storage, 0, level_max) >= new_morton_intervals[mpi_rank] );
      assert( compute_morton( storage, getNumOctants()-1, level_max) < new_morton_intervals[mpi_rank+1] );
    }
    else 
    {
      std::cout << "Rank " << mpi_rank << ": actual morton interval [EMPTY]" << std::endl;
      std::cout << "WARNING : Rank has 0 octant, this is probably not okay" << std::endl;
    } 

    assert(this->getNumOctants() > 0); // Process cannot be empty

    return res;
}

void AMRmesh_hashmap_new::loadBalance_userdata( level_t compact_levels, DataArrayBlock& userData )
{
  auto ghostmap = this->loadBalance(compact_levels);
  GhostCommunicator_kokkos lb_comm(ghostmap.send_sizes, ghostmap.send_iOcts);  
  DataArrayBlock userData_new( userData.label(), userData.extent(0), userData.extent(1), lb_comm.getNumGhosts() );
  lb_comm.exchange_ghosts<2>(userData, userData_new);
  userData = userData_new;
}

void AMRmesh_hashmap_new::adapt(bool dummy)
{
  int mpi_size = mpi_comm.MPI_Comm_size();
  int mpi_rank = mpi_comm.MPI_Comm_rank();
  level_t level_max = pdata->level_max;

  using OctantIndex = LightOctree_hashmap::OctantIndex;

  LightOctree_hashmap lmesh(this, pdata->level_min, pdata->level_max);
  LightOctree_storage<> old_storage_device = this->getStorage();

  int ndim = lmesh.getNdim();
  oct_index_t nbOcts = getNumOctants();
  oct_index_t nbGhosts = getNumGhosts();

  // Double buffering for markers
  Kokkos::View<int*, Kokkos::LayoutLeft> markers_device_in("adapt::markers", nbOcts);
  Kokkos::View<int*, Kokkos::LayoutLeft> markers_ghosts_device("adapt::markers_ghost", this->getNumGhosts());
  // Helper functions for markers
  auto getMarker = KOKKOS_LAMBDA( const OctantIndex& iOct ) -> int
  { 
    if( iOct.isGhost )
      return markers_ghosts_device( iOct.iOct );
    else
      return markers_device_in( iOct.iOct );
  };
  
  // Compute the lowest marker possible for local octant taking into account neighbor octant
  auto best_marker = KOKKOS_LAMBDA( OctantIndex iOct, int marker_current, OctantIndex iOct_n, int marker_neighbor )
  {
    int level_current = lmesh.getLevel(iOct);
    int level_neighbor = lmesh.getLevel(iOct_n);
    
    auto are_siblings = [&]()
    {
      auto pos_current = old_storage_device.get_logical_coords( iOct );
      auto pos_neighbor = old_storage_device.get_logical_coords( iOct );

      return pos_current[IX]/2 == pos_neighbor[IX]/2
        &&   pos_current[IY]/2 == pos_neighbor[IY]/2
        &&   pos_current[IZ]/2 == pos_neighbor[IZ]/2;
        
    };    

    // If octants are siblings and local cannot be coarsened because of partial coarsening
    if( marker_current == -1 && marker_neighbor != -1 && are_siblings() )
    {
      marker_current = 0; // Cancel coarsening
    }
    // If current marker violates 2:1 (too coarse compared to neighbor)
    if( level_current+marker_current < level_neighbor+marker_neighbor-1 )
    {
      // Set to smallest compatible marker
      return (level_neighbor-level_current)+marker_neighbor-1;
    }
    else
      return marker_current;
  };

  // Compute correct markers : 2:1 balance and remove partially coarsened octants
  {
    Kokkos::View<int*, Kokkos::LayoutLeft> markers_device_out("adapt::markers", nbOcts);
    auto setMarker = KOKKOS_LAMBDA( const OctantIndex& iOct, int marker )
    {
      assert( !iOct.isGhost ); // Remote markers cannot be modified locally
      markers_device_out( iOct.iOct ) = marker;
    };

    // Check siblings for partial coarsening and modify marker if all siblings not coarsened
    auto check_partial_coarsen = KOKKOS_LAMBDA( oct_index_t iOct )
    {
      level_t level_current = lmesh.getLevel({iOct, false});
      int marker_current = getMarker( {iOct, false} );

      assert( marker_current >= -1 );
      assert( marker_current <= 1 );

      if( marker_current == -1 )
      {
        auto pos = old_storage_device.get_logical_coords( {iOct, false} );
        // Shift to get on which size siblings are
        int sx = (pos[IX]%2==0)?1:-1;
        int sy = (pos[IY]%2==0)?1:-1;
        int sz = (pos[IZ]%2==0)?1:-1;
        // Iterate over siblings
        for(int z=0; z<(ndim-1); z++)
        for(int y=0; y<2; y++)
        for(int x=0; x<2; x++)
        if( x!=0 || y!=0 || z!=0 )
        {
          auto ns = lmesh.findNeighbors({iOct, false},{(int8_t)(sx*x),(int8_t)(sy*y),(int8_t)(sz*z)});
          assert(ns.size()>0); // Siblings are never outside domain
          level_t level_siblings = lmesh.getLevel( ns[0] );
          assert( level_siblings >= level_current ); // Siblings cannot be coarser

          int marker_siblings = getMarker( ns[0] ); // only ns[0] if siblings are smaller coarsening is impossible anyway 
          // Cancel coarsening if siblings cannot be coarsened enough
          if( level_current+marker_current < level_siblings+marker_siblings )
            marker_current = 0;
        }
      }
    };
    
    // Check for 2:1 balance and modify marker to enforce these rules
    // return true if marker was modified, false otherwise
    auto check_21_cell = KOKKOS_LAMBDA( oct_index_t iOct )
    {
      int marker_current = getMarker( {iOct, false} );

      assert( marker_current >= -1 );
      assert( marker_current <= 1 );        

      if( marker_current != 1 ) // Cannot refine more
      {
        // Check neighborhood for 2:1 violations
        int nz_max = ndim == 2? 0:1;
        for( int8_t nz=-nz_max; nz<=nz_max; nz++ )
        for( int8_t ny=-1; ny<=1; ny++ )
        for( int8_t nx=-1; nx<=1; nx++ )
        if( nx!=0 || ny!=0 || nz!=0 )
        {
          auto ns = lmesh.findNeighbors({iOct,false}, {nx,ny,nz});
          for(int n=0; n<ns.size(); n++)
          {
            int marker_neighbor = getMarker( ns[n] );
            marker_current = best_marker( {iOct, false}, marker_current, ns[n], marker_neighbor );
          }
        }
      }

      assert( marker_current >= -1 );
      assert( marker_current <= 1 );

      setMarker( {iOct, false}, marker_current );

      return marker_current;
    };

    // Copy CPU markers to markers_device
    Kokkos::deep_copy( markers_device_in, pdata->markers );
    Kokkos::deep_copy( markers_device_out, markers_device_in );
    GhostCommunicator_kokkos ghost_comm( *this );
    ghost_comm.exchange_ghosts<0>(markers_device_in, markers_ghosts_device);

    // Clean Partial Coarsening a first time
    Kokkos::parallel_for( "adapt::check_partial_coarsen", nbOcts,
      KOKKOS_LAMBDA( oct_index_t iOct )
    {
      check_partial_coarsen(iOct);
    });
    Kokkos::deep_copy( markers_device_in, markers_device_out );
    ghost_comm.exchange_ghosts<0>(markers_device_in, markers_ghosts_device);

    // Check 2:1 for first time and add new potential 2:1 violations to recheck list
    Kokkos::View<uint32_t> recheck_count_device ( "recheck_count" );
    Kokkos::View<oct_index_t* > recheck_iOcts("recheck_iOcts", nbOcts );
    Kokkos::View<bool* > iOct_rechecked("iOct_rechecked", nbOcts );
    Kokkos::parallel_for("adapt::check_2_1", nbOcts,
      KOKKOS_LAMBDA( oct_index_t iOct )
    { 
      int marker_new = check_21_cell(iOct);
      int marker_old = getMarker( {iOct, false} );
      if( marker_new != marker_old)
      {
        // Check neighborhood for possible reverse 2:1 violations
        // And add violating octants to recompute list 
        int nz_max = ndim == 2? 0:1;
        for( int8_t nz=-nz_max; nz<=nz_max; nz++ )
        for( int8_t ny=-1; ny<=1; ny++ )
        for( int8_t nx=-1; nx<=1; nx++ )
        if( nx!=0 || ny!=0 || nz!=0 )
        {
          auto ns = lmesh.findNeighbors({iOct,false}, {nx,ny,nz});
          for(int n=0; n<ns.size(); n++)
          {
            OctantIndex iOct_n = ns[n];
            int marker_neighbor = getMarker( iOct_n );
            // If neighbor needs to be modified after update : add for recheck
            if( best_marker( iOct_n, marker_neighbor, {iOct, false}, marker_new ) != marker_neighbor )
            {
              assert( !iOct_n.isGhost ); // TODO : MPI
              // Atomic check if iOct_n was already added to recheck_iOcts
              if( !Kokkos::atomic_compare_exchange( &iOct_rechecked(iOct_n.iOct), false, true ) )
              {
                // Append iOct_n to recheck_iOcts
                uint32_t i = Kokkos::atomic_fetch_inc( &recheck_count_device() );
                recheck_iOcts(i) = iOct_n.iOct;
              }
            }
          }
        }
      }
    });
    Kokkos::deep_copy( markers_device_in, markers_device_out );

    auto recheck_count_host = Kokkos::create_mirror_view( recheck_count_device );
    Kokkos::deep_copy( recheck_count_host, recheck_count_device );

    // TODO : MPI
    while( recheck_count_host() > 0 )
    {
      std::cout << "recheck " << recheck_count_host() << std::endl;

      // reset recheck list
      // TODO : try fill()?
      recheck_count_device = Kokkos::View<uint32_t>("recheck_count");
      iOct_rechecked = Kokkos::View<bool* >("iOct_rechecked", nbOcts );
      Kokkos::View<oct_index_t* > recheck_iOcts_last = recheck_iOcts;
      recheck_iOcts = Kokkos::View<oct_index_t* >("recheck_iOcts", nbOcts );
      
      Kokkos::parallel_for("adapt::recheck_2_1", recheck_count_host(),
        KOKKOS_LAMBDA( uint32_t i_recheck )
      { 
        oct_index_t iOct = recheck_iOcts_last(i_recheck);
        int marker_new = check_21_cell(iOct);
        int marker_old = getMarker( {iOct, false} );
        if( marker_new != marker_old)
        {
          // Check neighborhood for possible reverse 2:1 violations
          // And add violating octants to recompute list 
          int nz_max = ndim == 2? 0:1;
          for( int8_t nz=-nz_max; nz<=nz_max; nz++ )
          for( int8_t ny=-1; ny<=1; ny++ )
          for( int8_t nx=-1; nx<=1; nx++ )
          if( nx!=0 || ny!=0 || nz!=0 )
          {
            auto ns = lmesh.findNeighbors({iOct,false}, {nx,ny,nz});
            for(int n=0; n<ns.size(); n++)
            {
              OctantIndex iOct_n = ns[n];
              int marker_neighbor = getMarker( iOct_n );
              // If neighbor needs to be modified after update : add for recheck
              if( best_marker( iOct_n, marker_neighbor, {iOct, false}, marker_new ) != marker_neighbor )
              {
                assert( !iOct_n.isGhost ); // TODO : MPI
                // Atomic check if iOct_n was already added to recheck_iOcts
                if( !Kokkos::atomic_compare_exchange( &iOct_rechecked(iOct_n.iOct), false, true ) )
                {
                  // Append iOct_n to recheck_iOcts
                  uint32_t i = Kokkos::atomic_fetch_inc( &recheck_count_device() );
                  recheck_iOcts(i) = iOct_n.iOct;
                }
              }
            }
          }
        }
      });

      Kokkos::deep_copy( recheck_count_host, recheck_count_device );
      Kokkos::deep_copy( markers_device_in, markers_device_out );  
    }





/*
    // Check all local cells a first time and mark them when modified
    Kokkos::View<uint32_t> modified_count_device ( "modified_count" );
    Kokkos::View<oct_index_t* > modified_iOcts("modified_iOcts", nbOcts );
    Kokkos::parallel_for( "adapt::check_initial_2:1", nbOcts, 
      KOKKOS_LAMBDA( oct_index_t iOct )
    {
      bool modified = check_21_cell(iOct);
      if( modified ) 
      { // Append iOct to modified_iOcts
        uint32_t i = Kokkos::atomic_fetch_inc( &modified_count_device() );
        modified_iOcts(i) = iOct;
      }
    });

    // Get modified_count on host
    auto modified_count_host = Kokkos::create_mirror_view(modified_count_device);
    Kokkos::deep_copy(modified_count_host, modified_count_device);

    // Compute global modified_count
    uint32_t modified_count_global;
    mpi_comm.MPI_Allreduce(&modified_count_host(), &modified_count_global, 1, MpiComm::MPI_Op_t::SUM );

    std::cout << "initial 2:1 modified : " << modified_count_host() << std::endl;

    // Compute origin rank and iOct of ghosts
    constexpr int GHOST_RANK = 0;
    constexpr int GHOST_IOCT = 1;
    Kokkos::View<uint32_t**, Kokkos::LayoutLeft> rank_iOct_ghosts("rank_iOct_ghost", nbGhosts, 2);
    { 
      Kokkos::View<uint32_t**, Kokkos::LayoutLeft> rank_iOct_local("rank_iOct_local", nbOcts, 2);
      Kokkos::parallel_for("adapt::compute_rank_iOct_local", nbOcts,
        KOKKOS_LAMBDA( oct_index_t iOct )
      {
        rank_iOct_local(iOct, GHOST_RANK) = mpi_rank;
        rank_iOct_local(iOct, GHOST_IOCT) = iOct;
      });      
      ghost_comm.exchange_ghosts<0>( rank_iOct_local, rank_iOct_ghosts);
    }

    // While markers were modified on any process
    while( modified_count_global > 0 )
    {
      // Compute cells to recheck and store them only once
      Kokkos::View<uint32_t> recheck_count_device ( "recheck_count" );
      Kokkos::View<oct_index_t* > recheck_iOcts("recheck_iOcts", nbOcts );
      Kokkos::View<bool* > iOct_rechecked("iOct_rechecked", nbOcts );
      Kokkos::View<uint32_t> recheck_ghost_count_device ( "recheck_ghost_count" );
      Kokkos::View<oct_index_t* > recheck_ghost_iOcts("recheck_ghost_iOcts", nbGhosts );
      Kokkos::View<bool* > iOct_ghost_rechecked("iOct_ghost_rechecked", nbGhosts );
      Kokkos::parallel_for( "adapt::compute_recheck_2:1", modified_count_host(), 
        KOKKOS_LAMBDA( uint32_t i_modified )
      {
        oct_index_t iOct = modified_iOcts(i_modified);

        // Add all neighbors of modified oct to recheck_iOcts
        int nz_max = ndim == 2? 0:1;
        for( int8_t nz=-nz_max; nz<=nz_max; nz++ )
        for( int8_t ny=-1; ny<=1; ny++ )
        for( int8_t nx=-1; nx<=1; nx++ )
        if( nx!=0 || ny!=0 || nz!=0 )
        {
          auto ns = lmesh.findNeighbors({iOct,false}, {nx,ny,nz});
          for(int n=0; n<ns.size(); n++)
          {
            OctantIndex iOct_n = ns[n];
          
            if( iOct_n.isGhost)
            {
              // Atomic check if iOct_n was already added to recheck_ghost_iOcts
              if( !Kokkos::atomic_compare_exchange( &iOct_ghost_rechecked(iOct_n.iOct), false, true ) )
              {
                // Append iOct_n to recheck_ghost_iOcts
                uint32_t i = Kokkos::atomic_fetch_inc( &recheck_ghost_count_device() );
                recheck_ghost_iOcts(i) = iOct_n.iOct;
              }
            }
            else
            {
              // Atomic check if iOct_n was already added to recheck_iOcts
              if( !Kokkos::atomic_compare_exchange( &iOct_rechecked(iOct_n.iOct), false, true ) )
              {
                // Append iOct_n to recheck_iOcts
                uint32_t i = Kokkos::atomic_fetch_inc( &recheck_count_device() );
                recheck_iOcts(i) = iOct_n.iOct;
              }
            }
          }
        }        
      });

      { // Communicate ghost to recheck and add them to recheck_iOcts
        auto recheck_ghost_count_host = Kokkos::create_mirror_view( recheck_ghost_count_device );
        Kokkos::deep_copy( recheck_ghost_count_host, recheck_ghost_count_device );
        
        // Compute number of ghosts to send to each rank
        Kokkos::View<int*> to_send_counts_device("to_send_count", mpi_size);        
        Kokkos::parallel_for( "adapt::communicate_recheck_2:1::count", recheck_ghost_count_host(), 
          KOKKOS_LAMBDA( uint32_t i_ghost )
        {
          oct_index_t iOct_ghost = recheck_ghost_iOcts(i_ghost);
          int target_rank = rank_iOct_ghosts(iOct_ghost, GHOST_RANK);
          Kokkos::atomic_inc( &to_send_counts_device( target_rank ) );
        });

        // Compute offsets to pack ghosts
        Kokkos::View<uint32_t*> to_send_offset("to_send_offset", mpi_size);
        Kokkos::parallel_scan( "adapt::communicate_recheck_offset", mpi_size,
          KOKKOS_LAMBDA(int rank, int& sum, bool final)
        {
          if(final) to_send_offset(rank) = sum;
          sum += to_send_counts_device(rank);
        });
        // Pack ghosts
        Kokkos::View<uint32_t*> to_send("to_send", recheck_ghost_count_host());
        Kokkos::parallel_for( "adapt::communicate_recheck::pack", recheck_ghost_count_host(), 
          KOKKOS_LAMBDA( uint32_t i_ghost )
        {
          oct_index_t iOct_ghost = recheck_ghost_iOcts(i_ghost);
          int target_rank = rank_iOct_ghosts(iOct_ghost, GHOST_RANK);
          int i_packed = Kokkos::atomic_fetch_inc( &to_send_offset( target_rank ) );
          to_send(i_packed) = rank_iOct_ghosts(iOct_ghost, GHOST_IOCT);
        });

        // Get send and recv counts on host
        auto to_send_counts_host = Kokkos::create_mirror_view(to_send_counts_device);
        Kokkos::deep_copy(to_send_counts_host, to_send_counts_device);
        std::vector<int> to_recv_counts_host(mpi_size);
        mpi_comm.MPI_Alltoall( to_send_counts_host.data(), 1, to_recv_counts_host.data(), 1 );
        int to_recv_count_total = 0;
        for( int i=0; i<mpi_size; i++ )
          to_recv_count_total += to_recv_counts_host[i];

        // Get remote octs to re check
        Kokkos::View<oct_index_t*> to_recv("to_recv", to_recv_count_total);
#ifdef MPI_IS_CUDA_AWARE
        mpi_comm.MPI_Alltoallv( to_send.data(), to_send_counts_host.data(), to_recv.data(), to_recv_counts_host.data() );
#else
        {
          auto to_send_host = Kokkos::create_mirror_view(to_send);
          auto to_recv_host = Kokkos::create_mirror_view(to_recv);
          Kokkos::deep_copy( to_send_host, to_send );
          mpi_comm.MPI_Alltoallv( to_send_host.data(), to_send_counts_host.data(), to_recv_host.data(), to_recv_counts_host.data() );
          Kokkos::deep_copy( to_recv, to_recv_host );
        }
#endif
        // Add recieved ghosts in the list of octs to recheck
        Kokkos::parallel_for( "adapt::add_recheck_ghosts", to_recv_count_total, 
        KOKKOS_LAMBDA( uint32_t i_recvd )
        {
          oct_index_t iOct = to_recv(i_recvd);

          // Atomic check if iOct was already added to recheck_iOcts
          if( !Kokkos::atomic_compare_exchange( &iOct_rechecked(iOct), false, true ) )
          {
            // Append iOct to recheck_ghost_iOcts
            uint32_t i = Kokkos::atomic_fetch_inc( &recheck_count_device() );
            recheck_iOcts(i) = iOct;
          }
        });
      }

      auto recheck_count_host = Kokkos::create_mirror_view(recheck_count_device);
      Kokkos::deep_copy(recheck_count_host, recheck_count_device);

      // Update input markers
      Kokkos::deep_copy( markers_device_in, markers_device_out );
      // Update input ghost markers
      ghost_comm.exchange_ghosts<0>(markers_device_in, markers_ghosts_device);

      // reset modified markers
      modified_count_device = Kokkos::View<uint32_t>( "modified_count" );
      //modified_iOcts = Kokkos::View<oct_index_t* >("modified_iOcts", nbOcts );
      // Check local cells marked for recheck and mark them when modified
      Kokkos::parallel_for( "adapt::recheck_2:1", recheck_count_host(), 
        KOKKOS_LAMBDA( uint32_t i_recheck )
      {
        oct_index_t iOct = recheck_iOcts(i_recheck);

        bool modified = check_21_cell(iOct);
        if( modified ) 
        { // Append iOct to modified_iOcts
          uint32_t i = Kokkos::atomic_fetch_inc( &modified_count_device() );
          modified_iOcts(i) = iOct;
        }
      });

      // Update modified_count_host and modified_count_global
      Kokkos::deep_copy(modified_count_host, modified_count_device);
      mpi_comm.MPI_Allreduce(&modified_count_host(), &modified_count_global, 1, MpiComm::MPI_Op_t::SUM );

      std::cout << "2:1 modified : " << modified_count_host() << std::endl;
    }

    // Update result markers and free temporary markers
    Kokkos::deep_copy( markers_device_in, markers_device_out );
    markers_device_out = Kokkos::View<int*, Kokkos::LayoutLeft>();

    */
  }

  // Apply corrected markers
  {
    int nSiblings = 4*(ndim-1);
    oct_index_t old_nbOcts = old_storage_device.getNumOctants();

    // Use parallel_scan to compute new_nbOcts and oct_offsets
    oct_index_t new_nbOcts = 0; // Number of octants after applying markers
    // Offset in new oct data where to write new octant(s) related to old octant
    Kokkos::View<oct_index_t*> oct_offsets("adapt::oct_offsets", old_nbOcts);
    Kokkos::parallel_scan("adapt::count_new_nbOcts", old_nbOcts,
      KOKKOS_LAMBDA( oct_index_t iOct_old, oct_index_t& iOct_new, bool final )
    {
      int marker = getMarker( {iOct_old, false} );
      auto pos = old_storage_device.get_logical_coords( {iOct_old, false} );

      // Compute number of octants written for iOct_old
      int nwrite = 0;
      {
        if     ( marker == 1 )  nwrite = nSiblings;
        else if( marker == 0 )  nwrite = 1;
        // Write coarsened oct when iOct_old is the first sibling
        // NOTE : ! first sibling may not be in same domain !
        else if( marker == -1)  nwrite = ( pos[IX]%2==0 && pos[IY]%2==0 && pos[IZ]%2==0 );
        else assert(false);
      }

      if(final) // Write offset in final pass
        oct_offsets( iOct_old ) = iOct_new;

      iOct_new += nwrite; // iOct_new is exclusive prefix sum for nwrite
    }, new_nbOcts);

    // Allocate new storage on device
    LightOctree_storage<> new_storage_device( ndim, new_nbOcts, 0 );

    // Write new octant data
    Kokkos::parallel_for( "adapt::apply", old_nbOcts,
      KOKKOS_LAMBDA( oct_index_t iOct_old )
    {
      level_t level = old_storage_device.getLevel( {iOct_old, false} );
      auto pos = old_storage_device.get_logical_coords( {iOct_old, false} );
      int marker = getMarker( {iOct_old, false} );
      oct_index_t iOct_new = oct_offsets( iOct_old );

      assert(marker == -1 || marker == 0 || marker == 1 ); // Only coarsen/refine one level is supported

      // int nwritten = 0; // Unused, but could be used for debug with parallel_reduce
      if( marker == 1 )
      { // Refine : write nSiblings suboctants
        for( int j=0; j<nSiblings; j++ )
        {
            int dz = j/(2*2);
            int dy = (j-dz*2*2)/2;
            int dx = j-dz*2*2-dy*2; // This is Z-curve order

            new_storage_device.set( {iOct_new + j, false}, 
              pos[IX]*2 + dx, 
              pos[IY]*2 + dy, 
              pos[IZ]*2 + dz, 
              level + 1 );
        }
        //nwritten = nSiblings;
      }
      else if (marker == 0)
      { // Not modified : copy old octant at nex position
        new_storage_device.set( {iOct_new, false}, 
              pos[IX], 
              pos[IY], 
              pos[IZ], 
              level);
        //nwritten = 1;
      }
      else if (marker == -1)
      {
        // Write coarsened oct only when iOct_old is the first sibling
        if( pos[IX]%2==0 && pos[IY]%2==0 && pos[IZ]%2==0 )
        {
          new_storage_device.set( {iOct_new, false}, 
                pos[IX]/2, 
                pos[IY]/2, 
                pos[IZ]/2, 
                level - 1);
          //nwritten = 1;
        }
        //else nwritten = 0;
      }
    });

    // Compute morton interval
    std::vector<morton_t> morton_intervals(mpi_size+1);
    {
      morton_t morton_interval_begin;
      if( storage.getNumOctants() != 0 )
      {
        Kokkos::View<morton_t> morton_interval_begin_device("morton_interval_begin");
        Kokkos::parallel_for( "adapt:compute_morton", 1, KOKKOS_LAMBDA(int)
        {
          morton_interval_begin_device() = compute_morton( new_storage_device, 0, level_max );
        });
        auto morton_interval_begin_host = Kokkos::create_mirror_view(morton_interval_begin_device);
        Kokkos::deep_copy( morton_interval_begin_host, morton_interval_begin_device );
        morton_interval_begin = morton_interval_begin_host();
      }
      else
        morton_interval_begin = 0;
      
      // TODO maybe just send to mpi_rank-1 ?
      mpi_comm.MPI_Allgather( &morton_interval_begin, morton_intervals.data(), 1);
      morton_intervals[mpi_size] = std::numeric_limits<morton_t>::max();
      for(int rank=mpi_size-1; rank>0; rank--)
        if( morton_intervals[rank] == 0 )
         morton_intervals[rank] = morton_intervals[rank+1];
    }
  
    // Compute and exchange ghosts
    pdata->ghostmap = discover_ghosts( new_storage_device, morton_intervals, pdata->level_max, this->periodic, this->mpi_comm );
    {
      int ndim = new_storage_device.getNdim();

      // Raw view for ghosts
      GhostCommunicator_kokkos ghost_comm( pdata->ghostmap.send_sizes,  pdata->ghostmap.send_iOcts );
      oct_index_t new_nbGhosts = ghost_comm.getNumGhosts();
      LightOctree_storage<> new_storage_device_ghosts( ndim, 0, new_nbGhosts );
      ghost_comm.exchange_ghosts<0>( new_storage_device.oct_data, new_storage_device_ghosts.oct_data );

      // We need to go through a temporary device storage because
      // subviews are non-contiguous and deep_copy is only supported in same memory space
      LightOctree_storage<> newnew_storage_device(ndim, new_nbOcts, new_nbGhosts );
      Kokkos::deep_copy( newnew_storage_device.getLocalSubview(), new_storage_device.getLocalSubview() );
      Kokkos::deep_copy( newnew_storage_device.getGhostSubview(), new_storage_device_ghosts.getGhostSubview() );

      // Overwrite local storage with new data
      this->storage = newnew_storage_device;      

      // compute total count and global index of first local octant
      {
        global_oct_index_t new_nbOcts_global = new_nbOcts;
        global_oct_index_t new_nbOcts_inclusive_prefix_sum;
        mpi_comm.MPI_Scan( &new_nbOcts_global, &new_nbOcts_inclusive_prefix_sum, 1, MpiComm::MPI_Op_t::SUM );
        this->first_local_oct = new_nbOcts_inclusive_prefix_sum - new_nbOcts_global;
        mpi_comm.MPI_Allreduce( &new_nbOcts_global, &this->total_num_octs, 1, MpiComm::MPI_Op_t::SUM );
        pdata->markers = markers_t("markers", new_nbOcts);
      }
    }     
  }
}


} // namespace dyablo