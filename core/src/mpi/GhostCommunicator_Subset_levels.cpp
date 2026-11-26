#include "GhostCommunicator_Subset_levels.hpp"

#include "amr/AMRmesh.h"
#include "amr/LightOctree.h"
#include "amr/OctantsByLevel.h"
#include "foreach_cell/Binned_iOcts.hpp"

namespace dyablo{

struct Subset_levels::Pdata
{
    LightOctree lmesh;
    std::shared_ptr<OctantsByLevel> octantsByLevel;

    template< typename GhostComm_t >
    using CacheMap_t = std::map< std::pair<std::string, int>, // (comm.unique_name(), level)
                                 std::unique_ptr<typename GhostComm_t::OctSubset> >;
    std::tuple< CacheMap_t<GhostCommunicator_full_blocks>,
                CacheMap_t<GhostCommunicator_partial_blocks>
    > caches_tuple;
};


namespace{


/// Helper function for Subset_levels::getGhostCommunicatorSubset_level
template<typename GhostComm_t>
typename GhostComm_t::OctSubset getGhostCommunicatorSubset_level_impl(dyablo::Subset_levels::Pdata& pdata, int level, const GhostComm_t& comm )
{
    using Subset_t = typename GhostComm_t::OctSubset;

    bool intermediate = comm.has_intermediates();

    auto& cache = std::get<Subset_levels::Pdata::CacheMap_t<GhostComm_t>>(pdata.caches_tuple);
    auto key = std::make_pair( comm.unique_name(), level );

    if( !cache.contains(key) )
    {
        const Kokkos::View<uint32_t*>& iOcts_send_full = comm.iOcts_send(); // Octants to send in full communicator (leaves or intermediates)
        
        const dyablo::LightOctree& lmesh = pdata.lmesh;
            
        int nbOcts = iOcts_send_full.size();
        auto gen_bin = KOKKOS_LAMBDA(uint32_t i)
        {
            uint32_t iOct = iOcts_send_full(i);
            return lmesh.getLevel( {iOct, false, intermediate} );
        };

        int level_max = (int)lmesh.get_level_max();
        Binned_iOcts iOcts_send_binned = bin_iOcts( level_max, nbOcts, gen_bin); // Not iOcts directly, but indices from iOcts_send_full
        auto iOcts_send_level = get_bin( iOcts_send_binned, level );
        auto iOcts_recv_level = intermediate ? pdata.octantsByLevel->ghost_intermediates(level) : pdata.octantsByLevel->ghost_leaves(level);
        std::unique_ptr<Subset_t> subset = std::make_unique<Subset_t>( comm, iOcts_send_level, iOcts_recv_level );
        cache.emplace( key, std::move(subset) );
    }

    return *cache.at( key );
}
    
} //namespace

GhostCommunicator_full_blocks::OctSubset Subset_levels::getGhostCommunicatorSubset_level( int level, const GhostCommunicator_full_blocks& comm )
{
    return getGhostCommunicatorSubset_level_impl(*pdata, level, comm);
}

GhostCommunicator_partial_blocks::OctSubset Subset_levels::getGhostCommunicatorSubset_level( int level, const GhostCommunicator_partial_blocks& comm )
{
    return getGhostCommunicatorSubset_level_impl(*pdata, level, comm);
}

Subset_levels::Subset_levels(AMRmesh& amr_mesh)
    : pdata( std::make_unique<Pdata>(
        Pdata
        {
            .lmesh=amr_mesh.getLightOctree(),
            .octantsByLevel = amr_mesh.getOctantsByLevel()
        }))
{/*empty*/}

Subset_levels::~Subset_levels() = default;

} // namespace dyablo