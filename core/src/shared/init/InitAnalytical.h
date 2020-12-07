#pragma once

/**
 * Interface to initialize user fields from an Analytical formula
 * A user-given (x,y,z) -> bool function is used to create initiale mesh refinement
 * A user-given (x,y,z) -> <field values> function is used to initialize the fields
 **/

namespace dyablo{
namespace init{

template<typename solver_t >
class InitAnalytical;

// template<typename solver_t >
// class InitAnalytical{
// public:
//   /**
//    * Use refine and data functions to fill user data in solver
//    **/
//   template< typename RefineFunctor, typename DataFunctor >
//   static void init( solver_t *psolver, const RefineFunctor& refine, const DataFunctor& data );
// };

}}