#include "AMRmesh.h"

#include "LightOctree.h"
#include "mpi/ViewCommunicator.h"
#include "utils/config/ConfigMap.h"
#include "UserData.h"
#include <Kokkos_StdAlgorithms.hpp>

namespace dyablo{

using Storage_t = LightOctree_storage< Kokkos::DefaultHostExecutionSpace::memory_space >;
using logical_coord_t = Storage_t::logical_coord_t;
using level_t = Storage_t::level_t;
using oct_index_t = uint32_t;
using global_oct_index_t = uint64_t;
using morton_t = uint64_t;
using markers_t = Kokkos::View<int*, Storage_t::MemorySpace>;

struct AMRmesh::PData
{
  int ndim;
  uint8_t level_min, level_max;
  Kokkos::Array<bool,3> periodic;
  
  Storage_t storage; 

  MpiComm mpi_comm;
  global_oct_index_t total_num_octs, first_local_oct;

  GhostMap_t ghostmap;
  markers_t markers;

  std::unique_ptr<LightOctree> lmesh;
  int lmesh_epoch = 0;
  int pmesh_epoch = 1;
};

namespace{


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
morton_t compute_morton( const LightOctree_storage<MemorySpace_t>& octs, const oct_index_t& iOct_local, level_t target_level)
{
  auto pos = octs.get_logical_coords({iOct_local, false});
  level_t level = octs.getLevel({iOct_local, false});
  morton_t m = compute_morton_key( pos[IX], pos[IY], pos[IZ] );
  return shift_level( m, target_level-level );
}

// get first iOct_local with morton(iOct_local) >= morton
oct_index_t lower_bound_morton( const Storage_t& octs, morton_t morton, level_t target_level )
{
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

AMRmesh::GhostMap_t discover_ghosts(
  const LightOctree_storage<>& storage_device,
  const std::vector<morton_t>& morton_intervals_,
  level_t level_max, 
  const Kokkos::Array<bool,3>& periodic,
  const MpiComm& mpi_comm)
{
  using CellMask = AMRmesh::GhostMap_t::CellMask;
  using Face = AMRmesh::GhostMap_t::Face;

  int mpi_rank = mpi_comm.MPI_Comm_rank();
  int mpi_size = mpi_comm.MPI_Comm_size();
  int ndim = storage_device.getNdim();

  // Copy morton_intervals to device
  Kokkos::View<morton_t*> morton_intervals_device("discover_ghosts::morton_intervals", morton_intervals_.size());
  {
    auto morton_intervals_host = Kokkos::create_mirror_view( morton_intervals_device  );
    std::copy( morton_intervals_.begin(), morton_intervals_.end(), morton_intervals_host.data() );
    Kokkos::deep_copy( morton_intervals_device, morton_intervals_host );
  }
  
  size_t neighbor_count_guess = storage_device.getNumOctants();
  Kokkos::UnorderedMap< NeighborPair, CellMask > neighborMap( neighbor_count_guess );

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
        DYABLO_ASSERT_KOKKOS_DEBUG( rank<mpi_size, "Rank not found for morton " );
        DYABLO_ASSERT_KOKKOS_DEBUG( morton_intervals_device(rank) <= morton && morton < morton_intervals_device(rank+1), 
                            "morton not within local interval" );
        return rank;
      };

      // Register current octant as ghost for neighbor_rank, aggregate masks for faces
      auto register_neighbor = [&]( int neighbor_rank, Face face )
      {
        if(neighbor_rank != mpi_rank)
        {
          CellMask faceMask = 1 << face;
          auto insert_result = neighborMap.insert( NeighborPair{iOct, neighbor_rank }, faceMask );
          if( insert_result.existing() )
          {
            int it = neighborMap.find(NeighborPair{iOct, neighbor_rank });
            Kokkos::atomic_or( &neighborMap.value_at( it ), faceMask );
          }
          else if( insert_result.failed() )
            first_fail_local = first_fail_local < iOct ? first_fail_local : iOct;
        }
      };

      Kokkos::Array<logical_coord_t, 3> pos = storage_device.get_logical_coords( {iOct, false} );
      level_t level = storage_device.getLevel( {iOct, false} );

      DYABLO_ASSERT_KOKKOS_DEBUG(find_rank(compute_morton(pos, level)) == mpi_rank, "Expected local rank but found remote instead");

      logical_coord_t max_ix = storage_device.cell_count(IX, level);
      logical_coord_t max_iy = storage_device.cell_count(IY, level);
      logical_coord_t max_iz = storage_device.cell_count(IZ, level);
      int dz_max = (ndim == 2)? 0:1;
      for( int dz=-dz_max; dz<=dz_max; dz++ )
      for( int dy=-1; dy<=1; dy++ )
      for( int dx=-1; dx<=1; dx++ )
      if(   (dx!=0 || dy!=0 || dz!=0)
          && (periodic[IX] || ( /* 0<=pos[IX]+dx && */ pos[IX]+dx<max_ix ))
          && (periodic[IY] || ( /* 0<=pos[IY]+dy && */ pos[IY]+dy<max_iy ))
          && (periodic[IZ] || ( /* 0<=pos[IZ]+dz && */ pos[IZ]+dz<max_iz )) )
      {
        Kokkos::Array<logical_coord_t, 3> pos_n{
          (pos[IX]+dx+max_ix)%max_ix, 
          (pos[IY]+dy+max_iy)%max_iy, 
          (pos[IZ]+dz+max_iz)%max_iz
        };
        morton_t morton_n = compute_morton( pos_n, level );
        int neighbor_rank = find_rank( morton_n );

        Face neighbor_face = Face::FACE_COUNT; // face of current cell facing neighbor
        if      ( dx==-1 ) neighbor_face = Face::XL; // Whole face is included for corners 
        else if ( dx== 1 ) neighbor_face = Face::XR; 
        else if ( dy==-1 ) neighbor_face = Face::YL;
        else if ( dy== 1 ) neighbor_face = Face::YR;
        else if ( dz==-1 ) neighbor_face = Face::ZL;
        else if ( dz== 1 ) neighbor_face = Face::ZR;
        else 
        {
          DYABLO_ASSERT_KOKKOS_DEBUG( false, "discover_ghosts : cannot determine face");
        }

        // Verify that the whole same-size virtual neighbor is owned by neighbor_rank
        // i.e : last suboctant of same-size neighbor is owned by the same MPI
        // TODO : get morton of last neighbor to filter even more
        morton_t morton_next = shift_level(morton_n, level-level_max) + 1;
                morton_next = shift_level(morton_next, level_max-level);
        if( level<level_max && morton_next < morton_intervals_device(neighbor_rank+1) )
        {// Neighbors are owned by only one MPI
          register_neighbor(neighbor_rank, neighbor_face);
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
            register_neighbor(neighbor_rank, neighbor_face);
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
  AMRmesh::GhostMap_t to_send{};
  {
    // Compute number of neighbors to send to each other rank
    Kokkos::View<oct_index_t*> to_send_count_device("discover_ghosts::to_send_count", mpi_size);
    auto to_send_count_host = Kokkos::create_mirror_view( to_send_count_device );        

    oct_index_t to_send_count_total = neighborMap.size();
    Kokkos::View<oct_index_t*> to_send_device("discover_ghosts::to_send", to_send_count_total);
    Kokkos::View<CellMask*> to_send_masks("discover_ghosts::masks", to_send_count_total);
    oct_index_t rank_first_offset = 0;
    for( int rank=0; rank<mpi_size; rank++ )
    {
      oct_index_t rank_count = 0;
      Kokkos::parallel_scan( "discover_ghosts::fill_neighbors", neighborMap.capacity(),
        KOKKOS_LAMBDA( uint32_t i, oct_index_t& offset_local, bool final)
      {
        if( neighborMap.valid_at(i) )
        {
          const NeighborPair& p = neighborMap.key_at(i);
          if( p.rank_neighbor == rank )
          {
            if(final)
            {
              oct_index_t offset = rank_first_offset + offset_local;
              to_send_device( offset ) = p.iOct_local;
              CellMask m = neighborMap.value_at(i);
              to_send_masks( offset ) = m;
            }
            offset_local++;
          }
        }
      }, rank_count);
      to_send_count_host(rank) = rank_count;
      rank_first_offset += rank_count;
    }

    Kokkos::deep_copy(to_send_count_device, to_send_count_host);
    to_send.send_sizes = to_send_count_device;
    to_send.send_iOcts = to_send_device;
    to_send.send_cell_masks = to_send_masks;
  }

  return to_send;  
}

void private_init(AMRmesh::PData& pdata, const Kokkos::Array<logical_coord_t,3>& coarse_grid_size)
{
  const int dim = pdata.ndim;
  const Storage_t& storage = pdata.storage;
  const MpiComm& mpi_comm = pdata.mpi_comm;
  DYABLO_ASSERT_HOST_RELEASE(dim == 3 || coarse_grid_size[IZ] == 1, "coarse_grid_size[IZ] must be 1 in 2D but is : " << coarse_grid_size[IZ]);

  level_t level_min = pdata.level_min;

  int mpi_rank = mpi_comm.MPI_Comm_rank();
  int mpi_size = mpi_comm.MPI_Comm_size();

  uint32_t full_cube_width = (1U << level_min);
  
  // Compute local octant count and first global octant index
  uint64_t first_local_oct = ((morton_t)mpi_rank * pdata.total_num_octs ) / (morton_t)mpi_size;
  pdata.first_local_oct = first_local_oct;
  uint64_t end_local_oct = ((morton_t)(mpi_rank+1) * pdata.total_num_octs ) / (morton_t)mpi_size;
  uint32_t nbOcts_local = end_local_oct - first_local_oct ;

  // Compute morton intervals
  std::vector<morton_t> morton_intervals( mpi_size+1 ); // 2D or 3D morton depending on `dim`
  if( coarse_grid_size[IX] == full_cube_width
  &&  coarse_grid_size[IY] == full_cube_width
  &&  ( coarse_grid_size[IZ] == full_cube_width || dim == 2 ) )
  { // If full cube We have an analytical formula for morton_intervals
    morton_t morton_max = pdata.total_num_octs;

    for(int i=0; i<=mpi_size; i++)
      morton_intervals[i] = ((morton_t)i * morton_max ) / (morton_t)mpi_size;    
  }
  else
  { // If not full cube we have to perform expensive scan to find load balancing
    morton_t morton_max = (dim == 3)? 
      compute_morton_key(coarse_grid_size[IX]-1, coarse_grid_size[IY]-1, coarse_grid_size[IZ]-1)+1:
      compute_morton_key(coarse_grid_size[IX]-1, coarse_grid_size[IY]-1)+1;      
    Kokkos::View<morton_t> first_morton_index_device("first_morton_index");
    Kokkos::parallel_scan( "AMRmesh::init::morton_intervals", morton_max,
      KOKKOS_LAMBDA( uint64_t morton, uint64_t& iOct_global, bool final )
    {
      logical_coord_t ix = morton_extract_coord<IX>(dim, morton);
      logical_coord_t iy = morton_extract_coord<IY>(dim, morton);
      logical_coord_t iz;
      if (dim==3)
        iz = morton_extract_coord<IZ>(dim,morton);
      else 
        iz = 0;

      if( ix < coarse_grid_size[IX] && iy < coarse_grid_size[IY] && iz < coarse_grid_size[IZ] )
      {
        if(final && iOct_global == first_local_oct)
          first_morton_index_device() = morton;

        iOct_global ++;
      }
    });
    auto first_morton_index_host = Kokkos::create_mirror_view( first_morton_index_device );
    Kokkos::deep_copy(first_morton_index_host, first_morton_index_device);

    mpi_comm.MPI_Allgather( &first_morton_index_host(), morton_intervals.data(), 1 );
    morton_intervals[mpi_size] = morton_max;
  }

  uint64_t morton_begin = morton_intervals[mpi_rank];
  uint64_t morton_end = morton_intervals[mpi_rank+1];

  // Fill local octs
  uint32_t nbOcts_added = 0;
  LightOctree_storage<> storage_device(dim, nbOcts_local, 0, level_min, coarse_grid_size);
  Kokkos::parallel_scan( "AMRmesh::init", 
    Kokkos::RangePolicy<>(morton_begin, morton_end),
    KOKKOS_LAMBDA( uint64_t morton, uint32_t& iOct, bool final )
  {
    logical_coord_t ix = morton_extract_coord<IX>(dim, morton);
    logical_coord_t iy = morton_extract_coord<IY>(dim, morton);
    logical_coord_t iz;
    if (dim==3)
      iz = morton_extract_coord<IZ>(dim,morton);
    else 
      iz = 0;

    if( ix < coarse_grid_size[IX] && iy < coarse_grid_size[IY] && iz < coarse_grid_size[IZ] )
    {
      if(final)
        storage_device.set( {iOct, false}, ix, iy, iz, level_min );

      iOct ++;
    }
  }, nbOcts_added);
  DYABLO_ASSERT_HOST_RELEASE( nbOcts_local == nbOcts_added, "Too few octs were added during Kokkos::scan : added " << nbOcts_added << ", expected " << nbOcts_local );

  // Exchange Ghosts

  std::vector<morton_t> morton_intervals_3D( mpi_size+1 );
  if( dim == 3 )
    morton_intervals_3D = morton_intervals;
  else
  {
    for(int i=0; i<=mpi_size; i++)
    {
      logical_coord_t ix = morton_extract_coord<IX>(2, morton_intervals[i]);
      logical_coord_t iy = morton_extract_coord<IY>(2, morton_intervals[i]);
      morton_intervals_3D[i] = compute_morton_key( ix, iy, 0 );
    }
  }
  pdata.ghostmap = discover_ghosts( storage_device, morton_intervals_3D, pdata.level_min, pdata.periodic, pdata.mpi_comm );
  ViewCommunicator ghost_comm( pdata.ghostmap.send_sizes, pdata.ghostmap.send_iOcts, mpi_comm  );
  oct_index_t nbGhosts = ghost_comm.getNumGhosts();
  LightOctree_storage<> storage_device_ghosts(dim, 0, nbGhosts, level_min, coarse_grid_size );
  ghost_comm.exchange_ghosts<0>( storage_device.oct_data, storage_device_ghosts.oct_data );

  LightOctree_storage<> storage_device2( dim, nbOcts_local, nbGhosts, level_min, coarse_grid_size );
  Kokkos::deep_copy( storage_device2.getLocalSubview(), storage_device.getLocalSubview() );
  Kokkos::deep_copy( storage_device2.getGhostSubview(), storage_device_ghosts.getGhostSubview() );

  pdata.storage = storage_device2.deep_copy<Storage_t::MemorySpace>();

  pdata.markers = markers_t( "markers", storage.getNumOctants() );

  std::cout << "AMRmesh initialized : " << storage.getNumOctants() << " ( "  << storage.getNumGhosts() << " ) " << std::endl;
}

} // namespace

AMRmesh::AMRmesh( int dim, const std::array<bool,3>& periodic, uint8_t level_min, uint8_t level_max, const MpiComm& mpi_comm)
: AMRmesh( dim, periodic, level_min, level_max, {(1U << level_min), (1U << level_min), (dim==3)?(1U << level_min):1 }, mpi_comm )
{}

AMRmesh::AMRmesh( int dim, const std::array<bool,3>& periodic, uint8_t level_min, uint8_t level_max, const std::array<uint32_t,3>& coarse_grid_size, const MpiComm& mpi_comm)
: pdata( std::make_unique<PData>
  (PData{
    .ndim = dim,
    .level_min =      level_min,
    .level_max =      level_max,
    .periodic =       Kokkos::Array<bool,3>{periodic[IX],periodic[IY],periodic[IZ]},
    .storage =        Storage_t(),
    .mpi_comm =       mpi_comm,
    .total_num_octs = coarse_grid_size[IX]*coarse_grid_size[IY]*coarse_grid_size[IZ],
    .first_local_oct = 0,
    .ghostmap{
      Kokkos::View<uint32_t*>("AMRmesh::ghostmap::send_sizes", mpi_comm.MPI_Comm_size()),
      Kokkos::View<uint32_t*>("AMRmesh::ghostmap::send_iOcts", 0)
    },
    /*
    .markers = 
    .lmesh = 
    .lmesh_epoch = 0,
    .pmesh_epoch = 1
    */
  }))
{
  DYABLO_ASSERT_HOST_RELEASE( level_min <= level_max, (int)level_min << " <= " << (int)level_max );
  DYABLO_ASSERT_HOST_RELEASE( coarse_grid_size[IX] <= (1U << level_min), "Coarse grid size too big for level_min : " << coarse_grid_size[IX] << " > " << (int)(1U << level_min) );
  DYABLO_ASSERT_HOST_RELEASE( coarse_grid_size[IY] <= (1U << level_min), "Coarse grid size too big for level_min : " << coarse_grid_size[IY] << " > " << (int)(1U << level_min) );
  DYABLO_ASSERT_HOST_RELEASE( coarse_grid_size[IZ] <= (dim==3)?(1U << level_min):1, "Coarse grid size too big for level_min : " << coarse_grid_size[IZ] << " > " << (int)(1U << level_min) );

  if(  level_min > 0
    && coarse_grid_size[IX] <= (1U << (level_min-1)) 
    && coarse_grid_size[IY] <= (1U << (level_min-1)) 
    && coarse_grid_size[IZ] <= ((dim==3)?(1U << (level_min-1)):0) )
  {
    std::cout << "WARNING : AMRmesh coarse grid size = {" << coarse_grid_size[IX] << ", " << coarse_grid_size[IY] << ", " << coarse_grid_size[IZ] << "} is too small for level_min = " << (int)level_min << "." << std::endl;
    std::cout << "WARNING : level_min could be decreased to " << std::ceil(std::log2( std::max({coarse_grid_size[IX], coarse_grid_size[IY], coarse_grid_size[IZ]}) )) << std::endl;
    DYABLO_ASSERT_HOST_RELEASE(false, "level_min too big for coarse grid size");
  }
  private_init( *pdata, {coarse_grid_size[IX], coarse_grid_size[IY], coarse_grid_size[IZ]} );
}

AMRmesh::~AMRmesh()
{}

AMRmesh::Parameters AMRmesh::parse_parameters(ConfigMap& configMap)
{
  Parameters res;
  int ndim = configMap.getValue<int>("mesh", "ndim", 3);
  res.dim = ndim;
  BoundaryConditionType bxmin  = configMap.getValue<BoundaryConditionType>("mesh","boundary_type_xmin", BC_ABSORBING);
  BoundaryConditionType bxmax  = configMap.getValue<BoundaryConditionType>("mesh","boundary_type_xmax", BC_ABSORBING);
  BoundaryConditionType bymin  = configMap.getValue<BoundaryConditionType>("mesh","boundary_type_ymin", BC_ABSORBING);
  BoundaryConditionType bymax  = configMap.getValue<BoundaryConditionType>("mesh","boundary_type_ymax", BC_ABSORBING);
  BoundaryConditionType bzmin  = configMap.getValue<BoundaryConditionType>("mesh","boundary_type_zmin", BC_ABSORBING);
  BoundaryConditionType bzmax  = configMap.getValue<BoundaryConditionType>("mesh","boundary_type_zmax", BC_ABSORBING);
  res.periodic = {
    bxmin == BC_PERIODIC || bxmax == BC_PERIODIC,
    bymin == BC_PERIODIC || bymax == BC_PERIODIC,
    bzmin == BC_PERIODIC || bzmax == BC_PERIODIC
  };

  if( configMap.hasValue( "amr","level_min" ) )
  {
    res.level_min = configMap.getValue<int>("amr","level_min");
    res.level_max = configMap.getValue<int>("amr","level_max", res.level_min + 3);
    uint32_t max_width = (1U << res.level_min);
    res.coarse_grid_size = { 
        configMap.getValue<uint32_t>("amr","coarse_oct_resolution_x", max_width ),
        configMap.getValue<uint32_t>("amr","coarse_oct_resolution_y", max_width ),
        configMap.getValue<uint32_t>("amr","coarse_oct_resolution_z", (ndim==3)?max_width:1 ) 
    };

    DYABLO_ASSERT_HOST_RELEASE( res.coarse_grid_size[IX] <= max_width, 
      "amr/coarse_oct_resolution_x (" << res.coarse_grid_size[IX] << ") is too big for level_min (" << res.level_min << "), max allowed is " << max_width );
    DYABLO_ASSERT_HOST_RELEASE( res.coarse_grid_size[IY] <= max_width, 
      "amr/coarse_oct_resolution_y (" << res.coarse_grid_size[IY] << ") is too big for level_min (" << res.level_min << "), max allowed is " << max_width );
    DYABLO_ASSERT_HOST_RELEASE( res.coarse_grid_size[IZ] <= ((ndim==3)?max_width:1), 
      "amr/coarse_oct_resolution_z (" << res.coarse_grid_size[IZ] << ") is too big for level_min (" << res.level_min << "), max allowed is " << ((ndim==3)?max_width:1) );
  
  }
  else if( configMap.hasValue("amr","coarse_oct_resolution_x") 
        && configMap.hasValue("amr","coarse_oct_resolution_y") 
        && ( ( ndim == 2 ) || configMap.hasValue("amr","coarse_oct_resolution_z") ) )
  {
    res.coarse_grid_size = { 
        configMap.getValue<uint32_t>("amr","coarse_oct_resolution_x" ),
        configMap.getValue<uint32_t>("amr","coarse_oct_resolution_y" ),
        configMap.getValue<uint32_t>("amr","coarse_oct_resolution_z", 1 ) 
    };

    uint32_t width = std::max({res.coarse_grid_size[IX], res.coarse_grid_size[IY], res.coarse_grid_size[IZ]} );
    res.level_min = configMap.getValue<int>( "amr", "level_min", std::ceil(std::log2( width ))  );
    res.level_max = configMap.getValue<int>( "amr", "level_max", res.level_min + 3);
  }

  return res;
}

uint8_t AMRmesh::getDim() const
{
  return pdata->storage.getNdim();
}

bool AMRmesh::getPeriodic(uint8_t i) const
{
  return pdata->periodic[i];
}

Kokkos::Array<uint32_t,3> AMRmesh::get_coarse_grid_size()
{
  return pdata->storage.coarse_grid_size;
}

int AMRmesh::get_max_supported_level()
{
  return 20; // Maybe more? (But never tested)
}

int AMRmesh::get_level_min() const
{
  return pdata->level_min;
}

int AMRmesh::get_level_max() const
{
  return pdata->level_max;
}

const Storage_t AMRmesh::getStorage() const
{
  return pdata->storage;
}

const LightOctree& AMRmesh::getLightOctree()
{
  // Update LightOctree if needed
  updateLightOctree();
  const LightOctree& lmesh = *(pdata->lmesh);
  DYABLO_ASSERT_HOST_RELEASE( lmesh.getNumOctants() == this->getNumOctants(), "LightOctree::getLightOctree() is outdated pmesh " << this->getNumOctants() << "octs vs lmesh " << lmesh.getNumOctants() << "octs" );
  DYABLO_ASSERT_HOST_RELEASE( lmesh.getNumGhosts() == this->getNumGhosts(), "LightOctree::getLightOctree() is outdated pmesh " << this->getNumGhosts() << "ghosts vs lmesh " << lmesh.getNumGhosts() << "ghosts" );
  return lmesh;
}

void AMRmesh::updateLightOctree()
{
  // Update LightOctree if needed
  if( pdata->pmesh_epoch != pdata->lmesh_epoch )
  {
    pdata->lmesh = nullptr;
    pdata->lmesh = std::make_unique<LightOctree>( this, pdata->level_min, pdata->level_max );
    pdata->lmesh_epoch = pdata->pmesh_epoch;
  }
}

template<typename Impl_t>
void AMRmesh_impl<Impl_t>::updateLightOctreeWithIntermediates(const uint8_t first_mpi_multigrid_level)
{ 
  // Update LightOctree in all cases
  // TODO: Necessary to increment lmesh_epoch? Useful for some monitoring somewhere?
  using morton_t = uint64_t;
  const Kokkos::View<morton_t*> morton_intervals = lmesh->getMortonIntervals();
  lmesh = nullptr;
  lmesh = std::make_unique<LightOctree>(
    this->getMesh().gettingStorage(), 
    this->getMesh().gettingStorageIntermediate(), 
    level_min, 
    level_max,
    first_mpi_multigrid_level,
    Kokkos::Array<bool,3>{  this->getMesh().getPeriodic(2*IX), 
                            this->getMesh().getPeriodic(2*IY), 
                            this->getMesh().getPeriodic(2*IZ) },
                            morton_intervals
  );
  DYABLO_ASSERT_HOST_RELEASE( lmesh->getNumOctants() == this->getNumOctants(), "LightOctree::getLightOctree() is outdated pmesh " << this->getNumOctants() << "octs vs lmesh " << lmesh->getNumOctants() << "octs" );
  DYABLO_ASSERT_HOST_RELEASE( lmesh->getNumGhosts() == this->getNumGhosts(), "LightOctree::getLightOctree() is outdated pmesh " << this->getNumGhosts() << "ghosts vs lmesh " << lmesh->getNumGhosts() << "ghosts" );
}

template<typename Impl_t>
const LightOctree& AMRmesh_impl<Impl_t>::getLightOctree()
{ 
  // Update LightOctree if needed
  updateLightOctree();
  DYABLO_ASSERT_HOST_RELEASE( lmesh->getNumOctants() == this->getNumOctants(), "LightOctree::getLightOctree() is outdated pmesh " << this->getNumOctants() << "octs vs lmesh " << lmesh->getNumOctants() << "octs" );
  DYABLO_ASSERT_HOST_RELEASE( lmesh->getNumGhosts() == this->getNumGhosts(), "LightOctree::getLightOctree() is outdated pmesh " << this->getNumGhosts() << "ghosts vs lmesh " << lmesh->getNumGhosts() << "ghosts" );
  return *lmesh; 
}

template<typename Impl_t>
void AMRmesh_impl<Impl_t>::deleteIntermediates() 
{ 
  // Update LightOctree if needed
  this->getMesh().deleteIntermediateStorage();
  lmesh->deleteIntermediates();

  DYABLO_ASSERT_HOST_RELEASE( this->getNumIntermediateOctants() == 0, "AMRmesh is outdated pmesh " << this->getNumIntermediateOctants() << " should be zero" );
  DYABLO_ASSERT_HOST_RELEASE( this->getNumIntermediateGhosts() == 0, "AMRmesh is outdated pmesh " << this->getNumIntermediateGhosts() << " should be zero" );
  DYABLO_ASSERT_HOST_RELEASE( lmesh->getNumIntermediateOctants() == 0, "LightOctree::getLightOctree() is outdated lmesh " << lmesh->getNumIntermediateOctants() << " should be zero" );
  DYABLO_ASSERT_HOST_RELEASE( lmesh->getNumIntermediateGhosts() == 0, "LightOctree::getLightOctree() is outdated lmesh " << lmesh->getNumIntermediateGhosts() << " should be zero" );
}

#ifdef DYABLO_COMPILE_PABLO
  template class AMRmesh_impl<AMRmesh_pablo>;
#endif
template class AMRmesh_impl<AMRmesh_hashmap>;
template class AMRmesh_impl<AMRmesh_hashmap_new>;
} //namespace dyablo
