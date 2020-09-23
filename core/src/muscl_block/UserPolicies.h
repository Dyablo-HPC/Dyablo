#pragma once

#include "muscl_block/BoundaryPolicy.h"

namespace dyablo{
namespace muscl_block{

template <typename Policy>
class Policy_factory{
private:
    using Policy_constructor = std::function< const Policy* ( const ConfigMap& configMap ) >;
    using Policy_map = std::map< std::string, Policy_constructor >;
    static Policy_map policies;
public:
    template< typename PolicyImpl >
    static bool register_policy(const std::string& name)
    {
        Policy_constructor ctor = []( const ConfigMap& configMap ){ return new PolicyImpl(configMap); };
        policies.insert({name, ctor});
        return true;
    }
    static const Policy* get_policy(const std::string& name, const ConfigMap& configMap)
    {
        try{
            auto policy_constructor = policies.at(name);
            return policy_constructor(configMap);
        } catch (const std::out_of_range& e) {
            throw std::runtime_error(std::string("Cannot find ") + Policy::policy_name + " \'" + name + "\'");
        }
    }
};

template <typename Policy>
typename Policy_factory<Policy>::Policy_map Policy_factory<Policy>::policies;

#define REGISTER_BOUNDARYPOLICY(name, type) bool type##_registered = Policy_factory<BoundaryPolicy_Base>::register_policy<type>(name);

struct UserPolicy{
    UserPolicy( const ConfigMap& configMap )
    {
        std::string boundaryPolicy_name = configMap.getString("boundary", "policy", "default");;
        boundaryPolicy = Policy_factory<BoundaryPolicy_Base>::get_policy(boundaryPolicy_name, configMap);
    }

    const BoundaryPolicy_Base* boundaryPolicy;
};


} //namespace dyablo
} //namespace muscl_block
