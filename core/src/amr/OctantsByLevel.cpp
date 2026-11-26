#include "amr/OctantsByLevel.h"

#include <optional>

#include "amr/LightOctree.h"
#include "foreach_cell/Binned_iOcts.hpp"

namespace dyablo {

struct OctantsByLevel::Pdata
{
  LightOctree lmesh;
  std::optional<Binned_iOcts> binned[2][2]; ///< [ghost][intermediate], built on first use
};

namespace {

/// Octants of one kind sorted by level (iOcts in increasing order inside each level)
Binned_iOcts bin_octants( const LightOctree& lmesh, bool ghost, bool intermediate )
{
  uint32_t nbOcts = ghost ? ( intermediate ? lmesh.getNumIntermediateGhosts() : lmesh.getNumGhosts() )
                          : ( intermediate ? lmesh.getNumIntermediates() : lmesh.getNumOctants() );
  return bin_iOcts( lmesh.get_level_max(), nbOcts,
    KOKKOS_LAMBDA( uint32_t iOct )
  {
    return (int)lmesh.getLevel( LightOctree::OctantIndex{ iOct, ghost, intermediate } );
  });
}

/// List of octants of `level` from `binned` (built on first use), level must be in the mesh
OctantsByLevel::iOcts_t get_octants( const LightOctree& lmesh, std::optional<Binned_iOcts>& binned, int level, bool ghost, bool intermediate )
{
  DYABLO_ASSERT_HOST_RELEASE( level >= (int)lmesh.get_level_min() && level <= (int)lmesh.get_level_max(),
    "OctantsByLevel : level " << level << " outside of mesh levels [" << (int)lmesh.get_level_min() << ", " << (int)lmesh.get_level_max() << "]" );

  if( !binned )
    binned = bin_octants( lmesh, ghost, intermediate );
  return get_bin( *binned, level );
}

} // namespace

OctantsByLevel::OctantsByLevel( const LightOctree& lmesh )
  : pdata( std::make_unique<Pdata>( Pdata{ lmesh, {} } ) )
{}

OctantsByLevel::OctantsByLevel( const OctantsByLevel& o )
  : pdata( std::make_unique<Pdata>( *o.pdata ) )
{}

OctantsByLevel& OctantsByLevel::operator=( const OctantsByLevel& o )
{
  if( this != &o )
    pdata = std::make_unique<Pdata>( *o.pdata );
  return *this;
}

OctantsByLevel::OctantsByLevel( OctantsByLevel&& ) = default;
OctantsByLevel& OctantsByLevel::operator=( OctantsByLevel&& ) = default;
OctantsByLevel::~OctantsByLevel() = default;

OctantsByLevel::iOcts_t OctantsByLevel::leaves( int level )
{
  return get_octants( pdata->lmesh, pdata->binned[false][false], level, false, false );
}

OctantsByLevel::iOcts_t OctantsByLevel::ghost_leaves( int level )
{
  return get_octants( pdata->lmesh, pdata->binned[true][false], level, true, false );
}

OctantsByLevel::iOcts_t OctantsByLevel::intermediates( int level )
{
  return get_octants( pdata->lmesh, pdata->binned[false][true], level, false, true );
}

OctantsByLevel::iOcts_t OctantsByLevel::ghost_intermediates( int level )
{
  return get_octants( pdata->lmesh, pdata->binned[true][true], level, true, true );
}

} // namespace dyablo
