#pragma once

namespace dyablo{
namespace init{

template< typename solver_t >
class InitialConditions{
public:
  virtual void init( solver_t *psolver ) = 0;
};

}
}