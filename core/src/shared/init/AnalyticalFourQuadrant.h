#pragma once

#include "shared/problems/initRiemannConfig2d.h"
#include "shared/enums.h"
#include "shared/init/InitAnalytical.h"
#include "shared/init/InitialConditions.h"
#include "shared/init/InitialConditionsFactory.h"

namespace dyablo {
namespace init{

/**
 * Init four quadrant (piecewise constant).
 *
 * Four quadrant 2D riemann problem.
 *
 * See article: Lax and Liu, "Solution of two-dimensional riemann
 * problems of gas dynamics by positive schemes",SIAM journal on
 * scientific computing, 1998, vol. 19, no2, pp. 319-340
 */
template< typename solver_t >
class InitFourQuadrant : public InitialConditions<solver_t>{
public:
  void init( solver_t *psolver)
  {
    // load problem specific parameters
    int configNumber = psolver->configMap.getInteger("riemann2d","config_number",0);
    real_t xt = psolver->configMap.getFloat("riemann2d","x",0.8);
    real_t yt = psolver->configMap.getFloat("riemann2d","y",0.8);

    HydroState2d S0, S1, S2, S3;
    getRiemannConfig2d(configNumber, S0, S1, S2, S3);
    
    primToCons_2D(S0, psolver->params.settings.gamma0);
    primToCons_2D(S1, psolver->params.settings.gamma0);
    primToCons_2D(S2, psolver->params.settings.gamma0);
    primToCons_2D(S3, psolver->params.settings.gamma0);

    HydroState3d U0{S0[0],S0[1],S0[2],S0[3],0};
    HydroState3d U1{S1[0],S1[1],S1[2],S1[3],0};
    HydroState3d U2{S2[0],S2[1],S2[2],S2[3],0};
    HydroState3d U3{S3[0],S3[1],S3[2],S3[3],0};

    auto refine = [=](Kokkos::Array<real_t, 3> center, Kokkos::Array<real_t, 3> cell_size)
    {
      const real_t x = center[IX];
      const real_t y = center[IY];
      //TODO : support non-square
      double cellSize2 = cell_size[IX]*0.75;

      bool should_refine = false;

      if ((x+cellSize2>= xt and x-cellSize2 < xt) or
	        (x-cellSize2<= xt and x+cellSize2 > xt) or
          (y+cellSize2>= yt and y-cellSize2 < yt) or
          (y-cellSize2<= yt and y+cellSize2 > yt)   )
          should_refine = true;

      return should_refine;
    };

    auto data = [=](Kokkos::Array<real_t, 3> center, Kokkos::Array<real_t, 3> cell_size) -> HydroState3d
    {
      const real_t x = center[IX];
      const real_t y = center[IY];

      if( x<xt && y<yt ) // quarter 2
        return U2;
      else if( x<xt && y>=yt ) // quarter 1
        return U1;
      else if( x>=xt && y<yt ) // quarter 3
        return U3;
      else if( x>=xt && y>=yt ) // quarter 0
        return U0;
      
      assert(false);
      return {};
    };

    InitAnalytical<solver_t>::init(psolver, refine, data);
  }
};

INITIALCONDITIONSFACTORY_REGISTER("four_quadrant", InitFourQuadrant);

} // namespace init
} // namespace dyablo