/**
 * File to automatically register initial conditions from files 
 * included from shared/init/UserInitialConditions.h 
 * 
 * This file must be included after defining CurrentSolver
 * ex : using CurrentSolver = dyablo::mucl_block::SolverHydroMusclBlock
 * And also after including the implementation of InitAnalytical for this solver * 
 * 
 * #include "shared/init/UserInitialConditions.h" contains header files for user-defined 
 * initial conditions using this template :
 * 
 * namespace dyablo {
 * namespace init{
  * template< typename solver_t >
  * class InitXXX : public InitialConditions<solver_t>{
  *   public
  *   void init( solver_t *psolver){
  * [...]
  *   }
  * };
  * INITIALCONDITIONSFACTORY_REGISTER("XXX", InitXXX);
 * }
 * }
 * (see AnalyticalBlast.h)
 **/

#include "shared/init/InitialConditionsFactory.h"

namespace dyablo{
namespace init{

namespace{
  /** 
   * InitialConditionsFactory to contain all inital conditions registered 
   * with INITIALCONDITIONSFACTORY_REGISTER in .h files (1)
   * This is initialized during dynamic initialization of static variables 
   * and then used to initialize singleton in InitialConditionsFactory::instance()
   * 
   * (https://en.cppreference.com/w/cpp/language/initialization#Dynamic_initialization)
   **/
  InitialConditionsFactory<CurrentSolver> register_init_InitialConditionsFactory;
  template< typename T >
  struct Registered{
    /**
     * boolean value to be initialized at dynamic initialization of static variables
     * Dynamic initialization is used to call register_init_InitialConditionsFactory.register_init()
     * for all initial condition registered with INITIALCONDITIONSFACTORY_REGISTER in .h files (1)
     **/
    static const bool value;
  };
}

/**
 * Macro to register initial conditions. has to be placed after definition of 
 * InitXXX<solver_t> in namespace dyablo::init
 **/
#define INITIALCONDITIONSFACTORY_REGISTER(name, type) template<> \
   const bool dyablo::init::Registered<type<CurrentSolver>>::value = \
   register_init_InitialConditionsFactory.register_init<type<CurrentSolver>>(name);

}
}

// Includes containing initial conditions here (1)
//--------------------------------------
#include "shared/init/UserInitialConditions.h"
//--------------------------------------

namespace dyablo{
namespace init{

template<>
InitialConditionsFactory<CurrentSolver> InitialConditionsFactory<CurrentSolver>::init_initialConditionsFactory()
{
  /** at this point :
   * - register_init_InitialConditionsFactory has been zero-initialized (static initialization)
   * - for each initial conditions IC<solver_t> registered with INITIALCONDITIONSFACTORY_REGISTER in included files:
   *   - Registered<IC<solver_t>>::value has been initialized (dynamic initialization)
   *   - Dynamic initialization registered IC<solver_t> with the name given in INITIALCONDITIONSFACTORY_REGISTER
   **/
  return register_init_InitialConditionsFactory;
}

} // namespace init
} // namespace dyablo