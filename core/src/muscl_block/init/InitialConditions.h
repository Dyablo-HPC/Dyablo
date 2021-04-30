#pragma once

#include "muscl_block/init/InitialConditions_base.h"

#define INITIALCONDITIONS_LEGACY( init_xxx, name ) \
namespace dyablo{ \
namespace muscl_block{ \
void init_xxx(SolverHydroMusclBlock*); \
class Init_legacy_##init_xxx : public InitialConditions{ \
  public: \
  virtual void init(SolverHydroMusclBlock* solver)  \
  {  \
    init_xxx(solver); \
  } \
  virtual ~Init_legacy_##init_xxx(){} \
}; }} \
FACTORY_REGISTER(dyablo::muscl_block::InitialConditionsFactory, dyablo::muscl_block::Init_legacy_##init_xxx, name);

INITIALCONDITIONS_LEGACY( init_blast, "blast");
INITIALCONDITIONS_LEGACY( init_implode, "implode");
INITIALCONDITIONS_LEGACY( init_sod, "sod");
INITIALCONDITIONS_LEGACY( init_kelvin_helmholtz      , "kelvin_helmholtz");
INITIALCONDITIONS_LEGACY( init_gresho_vortex      , "gresho_vortex");
INITIALCONDITIONS_LEGACY( init_four_quadrant      , "four_quadrant");
INITIALCONDITIONS_LEGACY( init_isentropic_vortex, "isentropic_vortex");
INITIALCONDITIONS_LEGACY( init_shu_osher      , "shu_osher");
INITIALCONDITIONS_LEGACY( init_double_mach_reflection , "double_mach_reflection");
INITIALCONDITIONS_LEGACY( init_rayleigh_taylor      , "rayleigh_taylor");

#undef INITIALCONDITIONS_LEGACY