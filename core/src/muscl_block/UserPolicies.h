#pragma once

#include "muscl_block/BoundaryPolicy.h"

namespace dyablo{
namespace muscl_block{

template <typename Policy>
class Policy_factory{
private:
    static std::map< std::string, std::unique_ptr<Policy> > policies;
public:
    template< typename PolicyImpl >
    static bool register_policy(const std::string& name)
    {
        policies.insert({name, std::make_unique<PolicyImpl>()});
        return true;
    }
    static const Policy* get_policy(const std::string& name)
    {
        try{
            return policies.at(name).get();
        } catch (const std::out_of_range& e) {
            throw std::runtime_error(std::string("Cannot find ") + Policy::policy_name + " \'" + name + "\'");
        }
    }
};

template <typename Policy>
std::map< std::string, std::unique_ptr<Policy> > Policy_factory<Policy>::policies;

#define REGISTER_BOUNDARYPOLICY(name, type) bool type##_registered = Policy_factory<BoundaryPolicy_Base>::register_policy<type>(name);

struct UserPolicy{
    UserPolicy( const std::string& boundaryPolicy_name )
    {
        boundaryPolicy = Policy_factory<BoundaryPolicy_Base>::get_policy(boundaryPolicy_name);
    }

    const BoundaryPolicy_Base* boundaryPolicy;
};


} //namespace dyablo
} //namespace muscl_block
