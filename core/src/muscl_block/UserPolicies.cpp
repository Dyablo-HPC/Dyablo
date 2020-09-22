#include "muscl_block/UserPolicies.h"

namespace dyablo{
namespace muscl_block{

constexpr char BoundaryPolicy_Base::policy_name[];
REGISTER_BOUNDARYPOLICY("default", BoundaryPolicy_default );

} //namespace dyablo
} //namespace muscl_block