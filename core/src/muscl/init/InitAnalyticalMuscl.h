#pragma once

#include "muscl/SolverHydroMuscl.h"
#include "shared/init/InitAnalytical.h"
#include "shared/HydroState.h"

namespace dyablo { 
namespace init {

/// Implementation of InitAnalytical interface for SolverHydroMuscl
template<>
class InitAnalytical<dyablo::muscl::SolverHydroMuscl>{
public:
  using solver_t = dyablo::muscl::SolverHydroMuscl;

  template< typename RefineFunctor, typename DataFunctor >
  static void init( solver_t *psolver, const RefineFunctor& refine, const DataFunctor& data )
  {
    using namespace dyablo::muscl;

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
      Kokkos::parallel_for( "muscl::InitAnalytic::refine",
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
      uint32_t nbTeams = configMap.getInteger("init","nbTeams",16);
      DataArrayHost& Udata_h = psolver->Uhost;
      Kokkos::parallel_for( "muscl_block::InitAnalytic::data",
                           Kokkos::RangePolicy<Kokkos::OpenMP>(0, nbOcts), 
                           [=]( uint32_t iOct )
      {
        // get octant size
        const real_t octSize = amr_mesh->getSize(iOct);
        // coordinates of the lower left corner
        const auto oct_center = amr_mesh->getCenter(iOct);

        Kokkos::Array<real_t, 3> cellSize = {octSize,octSize,octSize};
        Kokkos::Array<real_t, 3> cell_center = {oct_center[IX],oct_center[IY],oct_center[IZ]};

        HydroState3d celldata = data( cell_center, cellSize );

        Udata_h(iOct, fm[ID]) = celldata[ID] ;
        Udata_h(iOct, fm[IP]) = celldata[IP] ;
        Udata_h(iOct, fm[IU]) = celldata[IU] ;
        Udata_h(iOct, fm[IV]) = celldata[IV] ;

        if (params.dimType == THREE_D)
          Udata_h(iOct, fm[IW]) = celldata[IW] ;
      });
    }

    // Upload data on device
    Kokkos::deep_copy(psolver->U, psolver->Uhost);
  }
};

}// namespace muscl
}// namespace dyablo 