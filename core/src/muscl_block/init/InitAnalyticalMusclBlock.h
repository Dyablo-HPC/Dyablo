#pragma once

#include "shared/init/InitAnalytical.h"
#include "muscl_block/SolverHydroMusclBlock.h"
#include "shared/HydroState.h"

namespace dyablo { 
namespace init {

/// Implementation of InitAnalytical interface for SolverHydroMusclBlock
template<>
class InitAnalytical<dyablo::muscl_block::SolverHydroMusclBlock>{
public:
  using solver_t = dyablo::muscl_block::SolverHydroMusclBlock;

  template< typename RefineFunctor, typename DataFunctor >
  static void init( solver_t *psolver, const RefineFunctor& refine, const DataFunctor& data )
  {
    using namespace dyablo::muscl_block;

    std::shared_ptr<AMRmesh> amr_mesh  = psolver->amr_mesh;
    ConfigMap&               configMap = psolver->configMap;
    HydroParams&             params    = psolver->params;

    /* Initial global refinement, no parallelism required */
    int level_min = params.level_min;
    int level_max = params.level_max;

    for (uint8_t level=0; level<level_min; ++level)
      amr_mesh->adaptGlobalRefine();

    #if BITPIT_ENABLE_MPI==1
      // Load balance the octree over MPI processes
      amr_mesh->loadBalance();
    #endif

    /* Initial local refinement, mesh only */
    for (uint8_t level_refine=level_min; level_refine<level_max; ++level_refine) {
      // Mark cells for refinement
      {
        Kokkos::parallel_for( "muscl_block::InitAnalytic::refine",
                              Kokkos::RangePolicy<Kokkos::OpenMP>(0, amr_mesh->getNumOctants()),
                              [=]( uint32_t iOct )
        {
          // Skip cells already not refined at a coarser level
          uint8_t level = amr_mesh->getLevel(iOct);
          if (level == level_refine) 
          {
            auto c = amr_mesh->getCenter(iOct);
            auto s = amr_mesh->getSize(iOct);
            Kokkos::Array<real_t, 3> cell_center = {c[IX], c[IY], c[IZ]};
            Kokkos::Array<real_t, 3> cell_size = {s,s,s};
            bool should_refine = refine( cell_center, cell_size );

            if( should_refine )
            {
              amr_mesh->setMarker(iOct, 1);
            }
          }
        });
      }

      // Refine the mesh according to marking
      amr_mesh->adapt();

      // Update connectivity
      amr_mesh->updateConnectivity();

    #if BITPIT_ENABLE_MPI==1
      amr_mesh->loadBalance();
    #endif
    }

    /* Now that everything is refined, we initialize the data */

    // Field manager
    auto fm = psolver->fieldMgr.get_id2index();

    // Resizing the data to the size of the mesh
    psolver->resize_solver_data();

    // And data init
    //DataFunctor::apply(amr_mesh, params, configMap, fm, psolver->blockSizes, psolver->Uhost);
    {
      uint32_t nbOcts = amr_mesh->getNumOctants();
      auto blockSizes = psolver->blockSizes;
      uint32_t nbCells = psolver->nbCellsPerOct;
      uint32_t nbTeams = configMap.getInteger("init","nbTeams",16);
      DataArrayBlockHost& Udata_h = psolver->Uhost;
      using team_policy_t = Kokkos::TeamPolicy<Kokkos::OpenMP, Kokkos::IndexType<int32_t>>;
      Kokkos::parallel_for( "muscl_block::InitAnalytic::data",
                           team_policy_t(nbTeams,  Kokkos::AUTO()), 
                           [=]( team_policy_t::member_type member )
      {
        for( uint32_t iOct = member.league_rank(); iOct < nbOcts; iOct+=nbTeams)
        {
          // get octant size
          const real_t octSize = amr_mesh->getSize(iOct);
          Kokkos::Array<real_t, 3> cellSize = { 
              octSize/blockSizes[IX],
              octSize/blockSizes[IY],
              octSize/blockSizes[IZ]
          };
          // coordinates of the lower left corner
          const auto oct_pos = amr_mesh->getNode(iOct, 0);

          Kokkos::parallel_for( Kokkos::TeamVectorRange(member, nbCells),
                                [=](const int32_t index) {

            coord_t iCoord = index_to_coord<3>(index,blockSizes);

            Kokkos::Array<real_t, 3> cell_center = {
                oct_pos[IX] + iCoord[IX]*cellSize[IX] + cellSize[IX]/2,
                oct_pos[IY] + iCoord[IY]*cellSize[IY] + cellSize[IY]/2,
                oct_pos[IZ] + iCoord[IZ]*cellSize[IZ] + cellSize[IZ]/2,
            };

            HydroState3d celldata = data( cell_center, cellSize );

            Udata_h(index, fm[ID], iOct) = celldata[ID] ;
            Udata_h(index, fm[IP], iOct) = celldata[IP] ;
            Udata_h(index, fm[IU], iOct) = celldata[IU] ;
            Udata_h(index, fm[IV], iOct) = celldata[IV] ;

            if (params.dimType == THREE_D)
              Udata_h(index, fm[IW], iOct) = celldata[IW] ;
          });
        }
      });
    }


    // Upload data on device
    Kokkos::deep_copy(psolver->U, psolver->Uhost);
  }
};

}// namespace init
}// namespace dyablo 