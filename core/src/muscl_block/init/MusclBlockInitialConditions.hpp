#pragma once

#include "../SolverHydroMusclBlock.h"

/**
 * Interface to set initial conditions
 * init() is called at the beginning of the simulation to initialize U
 * 
 * To create new initial conditions you can either create your own implementation 
 * of MusclBlockInitialConditions or use the template MusclBlockInitialConditions_tmpl
 **/
class MusclBlockInitialConditions{
public:
  /**
   * Initialize fields in psolver->U
   * 
   * @param psolver solver to initialize
   **/
  void init( SolverHydroMusclBlock *psolver );
};