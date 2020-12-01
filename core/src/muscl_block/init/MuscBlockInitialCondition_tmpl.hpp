#include "MusclBlockInitialConditions.h"

/**
 * A generic implementation for the MusclBlockInitialConditions interface
 * 
 * @tparam RefineFunctor a fonctor that implements the RefineFunctor_interface 
 * @tparam DataFunctor a fonctor that implements the DataFunctor_interface 
 * (interfaces are here for documentation purpose)
 **/
template< typename RefineFunctor, typename DataFunctor >
class MusclBlockInitialConditions_tmpl{
public:
  /// @brief Functor to initialize AMR mesh refinement
  class RefineFunctor_interface{
  public:
    /**
     * @brief Iterate over octants and sets mesh markers for refinement
     * 
     * @param pmesh mesh to mark for refinement
     * @param configMap, params simulation parameters
     * @param level_refine apply() is called (level_max - level_min) times, 
     *                     level_refine is the current level of refinement
     * 
     * Markers are set with pmesh->setMarker()
     **/ 
    static void apply(std::shared_ptr<AMRmesh> pmesh,
                      ConfigMap     configMap,
		                  HydroParams   params,
		                  int           level_refine);    
  };

  /// @brief Functor to initialize user data after refinement
  class DataFunctor_interface{
    public:
      /** 
       * @brief Iterate over cells and set fields data in Udata_h
       * 
       * @param pmesh AMR mesh
       * @param params, configMap simulation parameters
       * @param fm field manager to match fields with index in Udata_h
       * @param blockSizes block sizes in Udata_h
       * @param Udata_h block user data : fields to fill
       **/
      static void apply(std::shared_ptr<AMRmesh> pmesh,
		                    HydroParams    params,
                        ConfigMap      configMap,
		                    id2index_t     fm,
                        blockSize_t    blockSizes,
                        DataArrayBlockHost Udata_h);
  };

  /**
   * @copydoc MusclBlockInitialConditions::Init
   * 
   * Use RefineFunctor and DataFunctor to initialize respectively 
   * mesh refinement and field data
   **/
  void init( SolverHydroMusclBlock *psolver )
  {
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
    for (uint8_t level=level_min; level<level_max; ++level) {
      // Mark cells for refinement
      RefineFunctor::apply(amr_mesh, configMap, params, level);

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
    DataFunctor::apply(amr_mesh, params, configMap, fm, psolver->blockSizes, psolver->Uhost);
    // Upload data on device
    Kokkos::deep_copy(psolver->U, psolver->Uhost);
  }
};