#include "amr/MapUserData_base.h"
#include "amr/CellIndexRemapper.h"
#include "mpi/GhostCommunicator_full_blocks.h"
#include "UserData.h"

namespace dyablo {

void MapUserData_base::save_old_mesh()
{
  this->lmesh_old = this->foreach_cell.get_amr_mesh().getLightOctree();
}

void MapUserData_base::remap( UserData& user_data )
{ 
  CellIndexRemapper remapper( this->lmesh_old, this->foreach_cell );

  UserData::FieldAccessor Uin = user_data.backup_and_realloc();
  UserData::FieldAccessor Uout;
  {
    std::vector<UserData::FieldAccessor::FieldInfo> all_fields;
    int i=0;
    for( const std::string& field : user_data.getEnabledFields() )
      all_fields.push_back({field, i++});
    Uout = user_data.getAccessor( all_fields );
  }

  using OctantIndex = LightOctree::OctantIndex;
  using pos_t = LightOctree::pos_t;
  int ndim = foreach_cell.getDim();   

  {
    LightOctree& lmesh_old = this->lmesh_old;
    const LightOctree& lmesh_new = this->foreach_cell.get_amr_mesh().getLightOctree();

    uint32_t nbOcts_new = lmesh_new.getNumOctants();

    // // (version where ghost coarsened are not at end of interval)
    // // Get a list of all coarsened ghost octants
    // Kokkos::View< uint32_t* > coarsened_ghosts("coarsened_ghosts", nbGhosts_old);
    // uint32_t coarsened_ghosts_count = 0;
    // Kokkos::parallel_scan( "Remap::list_ghost_coarsened", nbOcts_new,
    //   KOKKOS_LAMBDA( uint32_t iOct_new, uint32_t& count, bool final )
    // {
    //   OctantIndex iOct_old = remapper.get_old_octant({iOct_new, false});
    //   int level_old = lmesh_old.getLevel(iOct_old);
    //   int level_new = lmesh_new.getLevel({iOct_new, false});
    //   // Skip if not coarsened
    //   if( level_new < level_old )
    //   {
    //     // If last sibling is not ghost, everything is local
    //     int8_t dz_max = (ndim == 2)? 0:1;
    //     auto ns = lmesh_old.findNeighbors(iOct_old, {1,1,dz_max});
    //     DYABLO_ASSERT_KOKKOS_DEBUG( ns.size() == 1, "Sibling not found" );
    //     auto iOct_old_last = ns[0];
    //     if( iOct_old_last.isGhost ) 
    //     {
    //       for( int8_t dz=0; dz<=dz_max; dz++ )
    //       for( int8_t dy=0; dy<=1; dy++ )
    //       for( int8_t dx=0; dx<=1; dx++ )
    //       {
    //         auto ns = lmesh_old.findNeighbors(iOct_old, {dx,dy,dz});
    //         DYABLO_ASSERT_KOKKOS_DEBUG( ns.size() == 1, "Sibling not found" );
    //         auto iOct_old_n = ns[0];
    //         if( iOct_old_n.isGhost ) 
    //         {
    //           count++;
    //           if(final)
    //             coarsened_ghosts( count ) = iOct_old_n.iOct;
    //         }
    //       }
    //     }
    //   }
    // }, coarsened_ghosts_count);

    Kokkos::View< uint32_t[8] > coarsened_ghosts("coarsened_ghosts");
    uint32_t coarsened_ghosts_count = 0;
    Kokkos::parallel_reduce( "Remap::list_ghost_coarsened", 1,
      KOKKOS_LAMBDA( uint32_t dummy, uint32_t& count)
    {
      // Coarsened ghosts can only happen for last octant of process
      uint32_t iOct_new = nbOcts_new - 1;
      OctantIndex iOct_old = remapper.get_old_octant({iOct_new, false});
      int level_old = lmesh_old.getLevel(iOct_old);
      int level_new = lmesh_new.getLevel({iOct_new, false});
      // Skip if not coarsened
      if( level_new < level_old )
      {
        // If last sibling is not ghost, everything is local
        int8_t dz_max = (ndim == 2)? 0:1;
        for( int8_t dz=0; dz<=dz_max; dz++ )
        for( int8_t dy=0; dy<=1; dy++ )
        for( int8_t dx=0; dx<=1; dx++ )
        {
          auto ns = lmesh_old.findNeighbors(iOct_old, {dx,dy,dz});
          DYABLO_ASSERT_KOKKOS_DEBUG( ns.size() == 1, "Sibling not found" );
          auto iOct_old_n = ns[0];
          if( iOct_old_n.isGhost ) 
          {
            coarsened_ghosts( count ) = iOct_old_n.iOct;
            count++;
          }
        }
      }
    }, coarsened_ghosts_count);

    auto mpi_comm = GlobalMpiSession::get_comm_world();
    int nbProc = mpi_comm.MPI_Comm_size();

    Kokkos::View<real_t*[3], Kokkos::LayoutRight> coarsened_ghosts_pos("coarsened_ghosts_pos", coarsened_ghosts_count);
    Kokkos::View<uint32_t*> coarsened_ghosts_send_sizes("coarsened_ghosts_send_sizes", nbProc);
    Kokkos::parallel_for( "Remap::ghost_coarsened_pos", coarsened_ghosts_count,
      KOKKOS_LAMBDA(int i)
    {
      uint32_t iOct_ghost = coarsened_ghosts(i);
      auto pos = lmesh_old.getCenter({iOct_ghost,true});
      coarsened_ghosts_pos(i, IX) = pos[IX];
      coarsened_ghosts_pos(i, IY) = pos[IY];
      coarsened_ghosts_pos(i, IZ) = pos[IZ];

      int rank = lmesh_old.getDomainFromPos(pos);
      Kokkos::atomic_inc(&coarsened_ghosts_send_sizes( rank ));

      [[maybe_unused]] auto test_increasing_domain = [&]()
      {
        if( i==0 ) return true;

        auto pos_prev = lmesh_old.getCenter({iOct_ghost,true});
        int rank_prev = lmesh_old.getDomainFromPos(pos_prev);

        return rank >= rank_prev;
      };
      DYABLO_ASSERT_KOKKOS_DEBUG( test_increasing_domain(), "Internal error - Remap::ghost_coarsened : domain not increasing" );
    });

    auto coarsened_ghosts_send_sizes_host = Kokkos::create_mirror_view(coarsened_ghosts_send_sizes);
    Kokkos::View<uint32_t*> coarsened_locals_recv_sizes_device("coarsened_locals_recv_sizes", nbProc);
    auto coarsened_locals_recv_sizes_host = Kokkos::create_mirror_view(coarsened_locals_recv_sizes_device);
    mpi_comm.MPI_Alltoall( coarsened_ghosts_send_sizes_host.data(), 1, coarsened_locals_recv_sizes_host.data(), 1 );
    Kokkos::deep_copy(coarsened_locals_recv_sizes_device, coarsened_locals_recv_sizes_host);
    uint32_t coarsened_locals_count = 0;
    
    std::vector<int> pos_send_count(nbProc);
    std::vector<int> pos_recv_count(nbProc);
    for( int i=0; i<nbProc; i++ )
    {
      coarsened_locals_count += coarsened_locals_recv_sizes_host(i);
      pos_send_count[i] = 3*coarsened_ghosts_send_sizes_host(i);
      pos_recv_count[i] = 3*coarsened_locals_recv_sizes_host(i);
    }

    Kokkos::View<real_t*[3], Kokkos::LayoutRight> coarsened_locals_pos("coarsened_locals_pos", coarsened_locals_count);
    // TODO enable non-mpi-aware
    mpi_comm.MPI_Alltoallv(coarsened_ghosts_pos.data(), pos_send_count.data(), coarsened_locals_pos.data(), pos_recv_count.data());

    #ifdef MPI_IS_CUDA_AWARE 
    {
      mpi_comm.MPI_Alltoallv( coarsened_ghosts_pos.data(), pos_send_count.data(),
                              coarsened_locals_pos.data(), pos_recv_count.data());
    }
    #else
    {
      auto coarsened_ghosts_pos_host = Kokkos::create_mirror_view(coarsened_ghosts_pos);
      auto coarsened_locals_pos_host = Kokkos::create_mirror_view(coarsened_locals_pos);
      Kokkos::deep_copy(coarsened_ghosts_pos_host, coarsened_ghosts_pos);
      mpi_comm.MPI_Alltoallv( coarsened_ghosts_pos_host.data(), pos_send_count.data(), 
                              coarsened_locals_pos_host.data(), pos_recv_count.data() );
      Kokkos::deep_copy(coarsened_locals_pos, coarsened_locals_pos_host);
    }
    #endif
    
    Kokkos::View<uint32_t*> send_iOcts("iOct_send", coarsened_locals_count);
    Kokkos::parallel_for( "Remap::compute_send_iOcts", coarsened_locals_count,
      KOKKOS_LAMBDA( int i )
    {
      pos_t pos{coarsened_locals_pos(i, IX), coarsened_locals_pos(i, IY), coarsened_locals_pos(i, IZ)};
      OctantIndex iOct_local = lmesh_old.getiOctFromPos( pos );
      DYABLO_ASSERT_KOKKOS_DEBUG( !iOct_local.isGhost, "Internal error - Remap::ghost_coarsened : Oct should be local" );
      send_iOcts(i) = iOct_local.iOct;
    });

    ViewCommunicator block_comm(coarsened_locals_recv_sizes_device, send_iOcts);
    DYABLO_ASSERT_HOST_RELEASE( block_comm.getNumGhosts() == coarsened_ghosts_count, "Remap::ghost_coarsened : coarsened_ghosts_count mismatch" );
    
    auto& Ublock = Uin.fields.U;
    uint32_t elts_per_octs = Ublock.extent(0)*Ublock.extent(1);
    DataArrayBlock Ughost( "coarsened_ghosts_blocks", Ublock.extent(0), Ublock.extent(1), coarsened_ghosts_count);
    block_comm.exchange_ghosts<2>( Uin.fields.U, Ughost );
    
    Kokkos::parallel_for( "Remap:unpack_coarsened_ghosts", Ughost.size(),
                        KOKKOS_LAMBDA(uint32_t index)
    {
      uint32_t iOct = index/elts_per_octs;
      uint32_t iOct_dest = coarsened_ghosts(iOct);
      uint32_t i = index%elts_per_octs;
      uint32_t ivar = i/Ublock.extent(0);
      uint32_t iblock = i%Ublock.extent(0);

      Uin.fields.Ughost( iblock, ivar, iOct_dest ) = Ughost( iblock, ivar, iOct );
    });
  }

  remap_aux( Uin, Uout, remapper );

  // Deallocate fields_old before reallocating empty fields
  Uin = UserData::FieldAccessor();

  user_data.extend_fields();
}



} //namespace dyablo 