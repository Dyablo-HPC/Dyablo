/**
 * \file InitBlast.cpp
 * \author Pierre Kestener
 */

#include "InitBlast.h"
#include "InitAnalytic.h"

namespace dyablo {
namespace muscl_block {

// =======================================================
// =======================================================
/**
 * Hydrodynamical blast Test.
 * http://www.astro.princeton.edu/~jstone/Athena/tests/blast/blast.html
 *
 * Initial condition is mostly done on host, the final refined initial
 * condition data are uploaded to kokkos device.
 *
 */
void init_blast(SolverHydroMusclBlock *psolver)
{
  const auto dimType = psolver->params.dimType;
  // blast problem parameters
  BlastParams bParams(psolver->configMap);
  const real_t radius            = bParams.blast_radius;
  const real_t blast_center_x    = bParams.blast_center_x;
  const real_t blast_center_y    = bParams.blast_center_y;
  const real_t blast_center_z    = bParams.blast_center_z;
  const real_t blast_density_in  = bParams.blast_density_in;
  const real_t blast_density_out = bParams.blast_density_out;
  const real_t blast_pressure_in = bParams.blast_pressure_in;
  const real_t blast_pressure_out= bParams.blast_pressure_out;
  const real_t gamma0            = psolver->params.settings.gamma0;

  auto refine = [=](Kokkos::Array<real_t, 3> cell_center, Kokkos::Array<real_t, 3> cell_size)
  {
    real_t x = cell_center[IX];
    real_t y = cell_center[IY];
    real_t z = cell_center[IZ];

    //TODO : Add support for non-square cells
    real_t cellsize = cell_size[IX];

    real_t d2 = (x-blast_center_x)*(x-blast_center_x) +
                (y-blast_center_y)*(y-blast_center_y);

    if (dimType == THREE_D)
        d2 += (z-blast_center_z)*(z-blast_center_z);

    bool should_refine = ( fabs(sqrt(d2) - radius) < cellsize*0.75 );

    return should_refine;
  };

  auto data = [=](Kokkos::Array<real_t, 3> cell_center, Kokkos::Array<real_t, 3> cell_size) -> HydroState3d
  {
    real_t x = cell_center[IX];
    real_t y = cell_center[IY];
    real_t z = cell_center[IZ];

    real_t d2 = (x-blast_center_x)*(x-blast_center_x) +
                (y-blast_center_y)*(y-blast_center_y);

    if (dimType == THREE_D)
        d2 += (z-blast_center_z)*(z-blast_center_z);

    HydroState3d celldata;
    if (d2 < radius*radius) {
      celldata[ID] = blast_density_in;
      celldata[IP] = blast_pressure_in/(gamma0-1.0);
      celldata[IU] = 0.0;
      celldata[IV] = 0.0;
    } else {
      celldata[ID] = blast_density_out;
      celldata[IP] = blast_pressure_out/(gamma0-1.0);
      celldata[IU] = 0.0;
      celldata[IV] = 0.0;
    }

    if (dimType == THREE_D)
      celldata[IW] = 0.0;

    return celldata;
  };

  InitAnalytic::init(psolver, refine, data);
}

} // namespace muscl_block

} // namespace dyablo
