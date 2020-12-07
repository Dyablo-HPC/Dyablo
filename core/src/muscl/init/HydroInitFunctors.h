/**
 * \file HydroInitFunctor.h
 */
#ifndef HYDRO_INIT_FUNCTORS_H_
#define HYDRO_INIT_FUNCTORS_H_

#include "shared/init/InitialConditionsFactory.h"
#include "muscl/init/InitAnalyticalMuscl.h"
#include "shared/init/AnalyticalBlast.h"

namespace dyablo{
namespace init{

template<typename solver_t>
InitialConditionsFactory<solver_t> InitialConditionsFactory<solver_t>::init_initialConditionsFactory()
{
  InitialConditionsFactory<solver_t> res;
  res.register_init<InitBlast<solver_t>>("blast");
  return res;
}

template class InitBlast<dyablo::muscl::SolverHydroMuscl>;

} // namespace init
} // namespace dyablo

namespace dyablo {
namespace muscl {

class SolverHydroMuscl;

// this is were actual initialization happens
void init_implode(SolverHydroMuscl *psolver);
void init_sod(SolverHydroMuscl *psolver);
void init_kelvin_helmholtz(SolverHydroMuscl *psolver);
void init_gresho_vortex(SolverHydroMuscl *psolver);
void init_four_quadrant(SolverHydroMuscl *psolver);
void init_isentropic_vortex(SolverHydroMuscl *psolver);
void init_rayleigh_taylor(SolverHydroMuscl *psolver);
void init_shu_osher(SolverHydroMuscl *psolver);

} // namespace muscl
} // namespace dyablo

#endif // HYDRO_INIT_FUNCTORS_H_
