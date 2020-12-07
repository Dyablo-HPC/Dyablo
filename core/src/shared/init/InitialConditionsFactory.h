/**
 * Defines factory for Initial conditions
 **/
#pragma once

#include <string>
#include <memory>
#include <map>
#include <iostream>
#include "InitialConditions.h"

namespace dyablo{
namespace init{

template<typename solver_t>
class InitialConditionsFactory{
public:
  /**
   * Get the instance of InitialConditions registered at this name
   * Returns nullptr when no InitialConditions correspond to the name
   **/
  InitialConditions<solver_t>* getInit(std::string& name)
  {
    auto it = init_map.find(name);

    if( it == init_map.end() )
      return nullptr;
    else
      return it->second;
  }

  template< typename init_t >
  bool register_init( const std::string& name )
  {
    init_map[name] = new init_t;
    return true;
  }

  void print_registered()
  {
    std::cout << "Registered initial conditions : " << init_map.size() << std::endl;
    for(const auto& p : init_map)
      std::cout << " - " << p.first << std::endl;
  }

  static InitialConditionsFactory& instance()
  {
    static InitialConditionsFactory singleton = init_initialConditionsFactory();
    return singleton;
  }
private:
  std::map<std::string, InitialConditions<solver_t>*> init_map;

  static InitialConditionsFactory init_initialConditionsFactory();
};

} // namespace init
} // namespace dyablo