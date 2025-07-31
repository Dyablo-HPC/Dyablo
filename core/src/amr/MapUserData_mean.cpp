#include "amr/MapUserData_base.h"

#include "amr/CellIndexRemapper.h"
#include "mpi/GhostCommunicator_full_blocks.h"
#include "UserData.h"

namespace dyablo {

/**
 * Implementation of MapUserData using mean of smaller cells when coarseneing
 **/
class MapUserData_mean : public MapUserData{
public: 
  MapUserData_mean(
                ConfigMap& configMap,
                ForeachCell& foreach_cell,
                Timers& timers )
    : foreach_cell(foreach_cell)
  {}
  
  ~MapUserData_mean(){}

  void save_old_mesh() override
  {
    this->lmesh_old = this->foreach_cell.get_amr_mesh().getLightOctree();
  }

  void remap( UserData& user_data ) override
  {
    UserData::FieldAccessor fields_old = user_data.backup_and_realloc();
    UserData::FieldAccessor fields_new;
    {
      std::vector<UserData::FieldAccessor::FieldInfo> all_fields;
      int i=0;
      for( const std::string& field : user_data.getEnabledFields() )
        all_fields.push_back({field, i++});
      fields_new = user_data.getAccessor( all_fields );
    }

    remap_aux( fields_old, fields_new );

    // Deallocate fields_old before reallocating empty fields
    fields_old = UserData::FieldAccessor();

    user_data.extend_fields();
  }

  void remap_aux( const UserData::FieldAccessor& Uin, const UserData::FieldAccessor& Uout ) 
  {
    using OctantIndex = LightOctree::OctantIndex;
    using CellIndex = ForeachCell::CellIndex;
    using pos_t = LightOctree::pos_t;
    int ndim = foreach_cell.getDim();
    int nbfields = Uin.nbFields();

    CellIndexRemapper remapper( this->lmesh_old, this->foreach_cell );

    {
      LightOctree& lmesh_old = this->lmesh_old;
      const LightOctree& lmesh_new = this->foreach_cell.get_amr_mesh().getLightOctree();

      uint32_t nbOcts_new = lmesh_new.getNumOctants();
      uint32_t nbGhosts_old = lmesh_old.getNumGhosts();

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
      int local_rank = mpi_comm.MPI_Comm_rank();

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

      Kokkos::View<uint32_t*> coarsened_locals_recv_sizes("coarsened_locals_recv_sizes", nbProc);
      mpi_comm.MPI_Alltoall( coarsened_ghosts_send_sizes.data(), 1, coarsened_locals_recv_sizes.data(), 1 );
      uint32_t coarsened_locals_count = 0;
      
      Kokkos::View<int*> pos_send_count("pos_send_count", nbProc);
      Kokkos::View<int*> pos_recv_count("pos_recv_count", nbProc);
      for( int i=0; i<nbProc; i++ )
      {
        coarsened_locals_count += coarsened_locals_recv_sizes(i);
        pos_send_count(i) = 3*coarsened_ghosts_send_sizes(i);
        pos_recv_count(i) = 3*coarsened_locals_recv_sizes(i);
      }

      Kokkos::View<real_t*[3], Kokkos::LayoutRight> coarsened_locals_pos("coarsened_locals_pos", coarsened_locals_count);
      mpi_comm.MPI_Alltoallv(coarsened_ghosts_pos.data(), pos_send_count.data(), coarsened_locals_pos.data(), pos_recv_count.data());
      
      Kokkos::View<uint32_t*> send_iOcts("iOct_send", coarsened_locals_count);
      Kokkos::parallel_for( "Remap::compute_send_iOcts", coarsened_locals_count,
        KOKKOS_LAMBDA( int i )
      {
        pos_t pos{coarsened_locals_pos(i, IX), coarsened_locals_pos(i, IY), coarsened_locals_pos(i, IZ)};
        OctantIndex iOct_local = lmesh_old.getiOctFromPos( pos );
        DYABLO_ASSERT_KOKKOS_DEBUG( !iOct_local.isGhost, "Internal error - Remap::ghost_coarsened : Oct should be local" );
        send_iOcts(i) = iOct_local.iOct;
      });

      ViewCommunicator block_comm(coarsened_locals_recv_sizes, send_iOcts);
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
    
    {      
      foreach_cell.foreach_cell( "MapUserData_mean::remap", Uout.getShape(),
        KOKKOS_LAMBDA( const CellIndex& iCell_Uout )
      {
        CellIndex iCell_Uin = remapper.get_old_cell( iCell_Uout );

        if( iCell_Uin.level_diff() >= 0 )
        {
          for(int ivar=0; ivar<nbfields; ivar++)
            Uout.at_ivar( iCell_Uout, ivar ) = Uin.at_ivar( iCell_Uin, ivar );
        }
        else
        {
          for(int ivar=0; ivar<nbfields; ivar++)
            Uout.at_ivar( iCell_Uout, ivar ) = 0;

          int nsubcells = (ndim-1) * 2 * 2;
          for(int8_t dz=0; dz<(ndim-1); dz++)
            for(int8_t dy=0; dy<2; dy++)
              for(int8_t dx=0; dx<2; dx++)
              {
                CellIndex iCell_Uin_n = iCell_Uin.getNeighbor_ghost({dx,dy,dz}, Uin.getShape());
                for(int ivar=0; ivar<nbfields; ivar++)
                  Uout.at_ivar( iCell_Uout, ivar ) += Uin.at_ivar( iCell_Uin_n, ivar ) / nsubcells;
              }
        }
      });
    }
  }

private:
  ForeachCell& foreach_cell;
  LightOctree lmesh_old;
};

} // namespace dyablo;

FACTORY_REGISTER( dyablo::MapUserDataFactory , dyablo::MapUserData_mean, "MapUserData_mean")
