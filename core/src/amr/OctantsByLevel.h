#pragma once

#include <memory>

#include <Kokkos_Core.hpp>

#include "amr/LightOctree_forward.h"

namespace dyablo {

/**
 * Lists of the octants of each level for one state of an AMRmesh
 *
 * Use the instance shared by the mesh : AMRmesh::getOctantsByLevel(), and get it again after the mesh
 * is modified (as for AMRmesh::getLightOctree()).
 * Lists contain iOcts (as in LightOctree::OctantIndex) in strictly increasing order. They are built on first
 * use and never modified afterwards. Copies share the lists already built.
 **/
class OctantsByLevel
{
public:
  using iOcts_t = Kokkos::View<const uint32_t*>;

  /// Prefer AMRmesh::getOctantsByLevel(). lmesh is copied : later modifications of the mesh are never seen
  explicit OctantsByLevel( const LightOctree& lmesh );
  OctantsByLevel( const OctantsByLevel& );
  OctantsByLevel& operator=( const OctantsByLevel& );
  OctantsByLevel( OctantsByLevel&& );
  OctantsByLevel& operator=( OctantsByLevel&& );
  ~OctantsByLevel();

  /// Local leaves of `level` (empty when level is outside [level_min, level_max] of the mesh)
  iOcts_t leaves( int level );
  /// Ghost leaves of `level`
  iOcts_t ghost_leaves( int level );
  /// Local intermediate octants of `level`
  iOcts_t intermediates( int level );
  /// Ghost intermediate octants of `level`
  iOcts_t ghost_intermediates( int level );

private:
  struct Pdata;
  std::unique_ptr<Pdata> pdata;
};

} // namespace dyablo
