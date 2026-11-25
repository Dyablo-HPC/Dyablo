#pragma once

#include <algorithm>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include <Kokkos_Core.hpp>

#include "real_type.h"
#include "VarIndex.h"
#include "foreach_cell/AMRBlockForeachCell_CellArray.h"
#include "utils/misc/Dyablo_assert.h"
#include "utils/misc/dyablo_tuple.h"

// FieldAccessor without UserData to prevent circular includes,
// and UserData.h includes ForeachCell.h. Include FieldAccessor.h instead of this file.

namespace dyablo {

/**
 * MAX_FIELD_COUNT of FieldAccessors with a dynamic number of fields
 * (e.g. UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT>, UserData::getAccessor<DYNAMIC_FIELD_COUNT>())
 * Any number of fields, field indices are stored in Kokkos::Views instead of Kokkos::Arrays
 **/
inline constexpr int DYNAMIC_FIELD_COUNT = -1;

///Default MAX_FIELD_COUNT of FieldAccessors (UserData::FieldAccessor, UserData::FieldAccessor_fulltree)
inline constexpr int DEFAULT_MAX_FIELD_COUNT = 20;

class GhostCommunicator_full_blocks;

namespace UserData_Impl{

struct UserData_Fields_Pdata;

using CellIndex = AMRBlockForeachCell_CellArray_impl::CellIndex;
using CellArray_shape = AMRBlockForeachCell_CellArray_impl::CellArray_shape;
using CellArray_global_ghosted = AMRBlockForeachCell_CellArray_impl::CellArray_global_ghosted;
/// Storage of one field : (cells per octant, octants then ghosts)
using FieldView_t = Kokkos::View<real_t**, Kokkos::LayoutLeft>;

struct UserData_FieldAccessor_FieldInfo
{
  std::string name; /// Name as in VarIndex.h
  VarIndex id; /// id to use to access with at()
};

inline void check_consecutive_varindex( const std::vector<UserData_FieldAccessor_FieldInfo>& fields_info )
{
    std::vector<bool> varindexes( fields_info.size() );
    for( const auto& [name, id] : fields_info )
    {
        DYABLO_ASSERT_HOST_RELEASE(id>=0 && id<(int)fields_info.size(), "VarIndex out of [0,fields_info.size()] : VarIndex must not have gaps");
        DYABLO_ASSERT_HOST_RELEASE(!varindexes[id], "Same Varindex used twice");
        varindexes[id] = true;
    }
}

/// Shape of all the fields of user_data (nbFields is not set)
const CellArray_shape& user_data_getShape( const UserData_Fields_Pdata& user_data );

const std::map<std::string, FieldView_t>& user_data_getMap( const UserData_Fields_Pdata& user_data, bool intermediate );

template<typename Ptr_t>
void fill_ptr_list( const UserData_Fields_Pdata& user_data, 
                    const std::vector<UserData_FieldAccessor_FieldInfo>& fields_info, 
                    bool has_intermediates,
                    Ptr_t* ptr_list )
{
    DYABLO_ASSERT_HOST_RELEASE( fields_info.size() > 0, "fields_info cannot be empty" );
    check_consecutive_varindex(fields_info);

    auto& fieldmap = user_data_getMap(user_data, has_intermediates);

    auto unknown_field_error = [&](std::string field_name)
    {
        std::stringstream s;
        s << "Could not find field '" << field_name << "' in UserData" << std::endl;
        s << "Available fields are :" << std::endl;
        for( auto& p : fieldmap )
        {
            s << " - '" << p.first << "'" << std::endl;
        }
        return s.str();
    };  

    for( const auto& [name, id] : fields_info )
    {
        DYABLO_ASSERT_HOST_RELEASE( fieldmap.contains(name), 
                                    unknown_field_error(name) );
        ptr_list[id] = fieldmap.at(name).data();
    }
}


/// Manage field ids for static FieldAccessor
template< int MAX_FIELD_COUNT_ >
class FieldAccessor_FieldManager
{
    template< int > friend class FieldAccessor_FieldManager; // For conversions from/to FieldAccessor_FieldManager<DYNAMIC_FIELD_COUNT>
private:
    static constexpr int MAX_FIELD_COUNT = MAX_FIELD_COUNT_;
    using FieldInfo = UserData_FieldAccessor_FieldInfo;

    int _nbFields = 0;
    Kokkos::Array<real_t*, MAX_FIELD_COUNT> var_to_ptr{};
public:
    FieldAccessor_FieldManager() = default;
    FieldAccessor_FieldManager(const FieldAccessor_FieldManager& ) = default;
    FieldAccessor_FieldManager(FieldAccessor_FieldManager& ) = default;
    FieldAccessor_FieldManager& operator=(const FieldAccessor_FieldManager& ) = default;
    FieldAccessor_FieldManager& operator=(FieldAccessor_FieldManager& ) = default;

    /// @param fields_info must contain all VarIndex in [0,size] (no gaps)
    FieldAccessor_FieldManager(const UserData_Fields_Pdata& user_data, const std::vector<FieldInfo>& fields_info, bool has_intermediates)
    : _nbFields( (int)fields_info.size() )
    {
        DYABLO_ASSERT_HOST_RELEASE( fields_info.size() <= MAX_FIELD_COUNT, "Too many fields for static FieldAccessor : " << fields_info.size() << " > " << MAX_FIELD_COUNT);
        
        fill_ptr_list(user_data, fields_info, has_intermediates, var_to_ptr.data());
    }

    /**
     * Conversion from a FieldAccessor_FieldManager with a dynamic number of fields
     * Checks (DYABLO_ASSERT_HOST_RELEASE) that the number of fields and every VarIndex fit in MAX_FIELD_COUNT
     * Defined after FieldAccessor_FieldManager<DYNAMIC_FIELD_COUNT>
     **/
    explicit FieldAccessor_FieldManager(const FieldAccessor_FieldManager<DYNAMIC_FIELD_COUNT>& o);

    /// Conversion from a FieldAccessor_FieldManager with a smaller static number of fields
    template< int MAX_FIELD_COUNT_o >
    requires ( MAX_FIELD_COUNT_o >= 0 && MAX_FIELD_COUNT_o < MAX_FIELD_COUNT )
    FieldAccessor_FieldManager(const FieldAccessor_FieldManager<MAX_FIELD_COUNT_o>& o)
      : _nbFields( o.nbFields() )
    {
        for( int i=0; i<_nbFields; i++ )
            var_to_ptr[i] = o.get_ptr_host(i);
    }

    /**
     * Fields of a CellArray : VarIndex i is field i of the array
     * Checks (DYABLO_ASSERT_HOST_RELEASE) that the fields fit in MAX_FIELD_COUNT
     **/
    explicit FieldAccessor_FieldManager(const CellArray_global_ghosted::View_t& U)
      : _nbFields( (int)U.extent(1) )
    {
        DYABLO_ASSERT_HOST_RELEASE( _nbFields <= MAX_FIELD_COUNT,
            "Too many fields to convert CellArray to FieldAccessor : " << _nbFields << " fields, MAX_FIELD_COUNT is " << MAX_FIELD_COUNT );
        for( int i=0; i<this->nbFields(); i++ )
            var_to_ptr[i] = U.data() + i*U.stride(1);
    }

    KOKKOS_INLINE_FUNCTION
    int nbFields() const
    {
        return _nbFields;
    }

    KOKKOS_INLINE_FUNCTION
    real_t* get_ptr_device(VarIndex var) const
    {
        return var_to_ptr[var];
    }

    // /!\ watch out this gets a DEVICE ptr on host
    real_t* get_ptr_host(VarIndex var) const
    {
        return var_to_ptr[var];
    }
};

/// Wrapper is needed to create Kokkos::View of pointers
struct FieldManager_ArrayPtr{
    real_t* ptr;
    FieldManager_ArrayPtr& operator=(real_t* p)
    {
        ptr = p;
        return *this;
    }
};

/// Manage field ids for dynamic FieldAccessor
template<>
class FieldAccessor_FieldManager<DYNAMIC_FIELD_COUNT>
{
    template< int > friend class FieldAccessor_FieldManager; // For conversions from/to FieldAccessor_FieldManager<MAX_FIELD_COUNT>
private:
    using FieldInfo = UserData_FieldAccessor_FieldInfo;
    using ArrayPtr = FieldManager_ArrayPtr;

    Kokkos::View<ArrayPtr*> var_to_ptr_device; // Index conversion for at()
    Kokkos::View<ArrayPtr*>::host_mirror_type var_to_ptr_host;

    explicit FieldAccessor_FieldManager(size_t size)
    : var_to_ptr_device(Kokkos::ViewAllocateWithoutInitializing("FieldAccessor_ptrs"), size),
      var_to_ptr_host(Kokkos::create_mirror_view(var_to_ptr_device))
    {}

public:
    FieldAccessor_FieldManager() = default;
    FieldAccessor_FieldManager(const FieldAccessor_FieldManager& ) = default;
    FieldAccessor_FieldManager(FieldAccessor_FieldManager& ) = default;
    FieldAccessor_FieldManager& operator=(const FieldAccessor_FieldManager& ) = default;
    FieldAccessor_FieldManager& operator=(FieldAccessor_FieldManager& ) = default;

    /// @param fields_info must contain all VarIndex in [0,size] (no gaps)
    FieldAccessor_FieldManager(const UserData_Fields_Pdata& user_data, const std::vector<FieldInfo>& fields_info, bool has_intermediates)
    : FieldAccessor_FieldManager(fields_info.size())
    {
        fill_ptr_list(user_data, fields_info, has_intermediates, var_to_ptr_host.data());

        Kokkos::deep_copy( Kokkos::DefaultExecutionSpace(), var_to_ptr_device, var_to_ptr_host );
    }

    /// Body of the conversion constructor from a static FieldAccessor_FieldManager
    /// (nvcc forbids extended lambdas in constructors and in non-public member functions)
    template< int MAX_FIELD_COUNT_o >
    requires ( MAX_FIELD_COUNT_o >= 0 )
    void init_static_to_dynamic(const FieldAccessor_FieldManager<MAX_FIELD_COUNT_o>& o)
    {
        auto& var_to_ptr_device = this->var_to_ptr_device;

        Kokkos::parallel_for( "FieldManager::init_var_to_ptr", o.nbFields(),
            KOKKOS_LAMBDA(int i)
        {
            var_to_ptr_device(i).ptr = o.get_ptr_device(i);
        });

        for( int i=0; i<o.nbFields(); i++ )
            var_to_ptr_host(i).ptr = o.get_ptr_host(i);
    }

    /// Body of the constructor from a CellArray
    /// (nvcc forbids extended lambdas in constructors and in non-public member functions)
    void init_array_to_dynamic(const CellArray_global_ghosted::View_t& U)
    {
        int nb_fields = (int)U.extent(1);

        auto& var_to_ptr_device = this->var_to_ptr_device;
        Kokkos::parallel_for( "FieldManager::init_var_to_ptr", nb_fields,
            KOKKOS_LAMBDA(int i)
        {
            var_to_ptr_device(i).ptr = U.data() + i*U.stride(1);
        });

        for( int i=0; i<nb_fields; i++ )
            var_to_ptr_host(i).ptr = U.data() + i*U.stride(1);
    }

    /// Conversion from a FieldAccessor_FieldManager with a static number of fields
    template< int MAX_FIELD_COUNT_o >
    requires ( MAX_FIELD_COUNT_o >= 0 )
    FieldAccessor_FieldManager(const FieldAccessor_FieldManager<MAX_FIELD_COUNT_o>& o)
    : FieldAccessor_FieldManager(o.nbFields())
    {
        init_static_to_dynamic(o);
    }

    /// Fields of a CellArray : VarIndex i is field i of the array
    explicit FieldAccessor_FieldManager(const CellArray_global_ghosted::View_t& U)
      : FieldAccessor_FieldManager( U.extent(1) )
    {
        init_array_to_dynamic(U);
    }

    KOKKOS_INLINE_FUNCTION
    int nbFields() const
    {
        return (int)this->var_to_ptr_device.size();
    }

    KOKKOS_INLINE_FUNCTION
    real_t* get_ptr_device(VarIndex var) const
    {
        return var_to_ptr_device(var).ptr;
    }

    // /!\ watch out this gets a DEVICE ptr on host
    real_t* get_ptr_host(VarIndex var) const
    {
        return var_to_ptr_host(var).ptr;
    }
};

template< int MAX_FIELD_COUNT >
FieldAccessor_FieldManager<MAX_FIELD_COUNT>::FieldAccessor_FieldManager(const FieldAccessor_FieldManager<DYNAMIC_FIELD_COUNT>& o)
  : _nbFields( o.nbFields() )
{
    DYABLO_ASSERT_HOST_RELEASE( _nbFields <= MAX_FIELD_COUNT,
        "Too many fields to convert to FieldAccessor : " << _nbFields << " fields, MAX_FIELD_COUNT is " << MAX_FIELD_COUNT );

    for( int i=0; i<MAX_FIELD_COUNT; i++ )
    {
        var_to_ptr[i] = i<_nbFields ?  o.get_ptr_host(i) : nullptr;
    }
}

struct FieldAccessor_Layout{
    uint32_t octStride;
    uint32_t nbOcts;
    uint32_t nbGhosts;
    uint32_t iOct_begin = 0; /// Local octant iOct is stored at iOct-iOct_begin (e.g. first octant of a patch)
};

template< bool has_intermediates, int MAX_FIELD_COUNT >
class UserData_FieldAccessor_impl
{
friend GhostCommunicator_full_blocks;
friend UserData_Fields_Pdata;
template< bool, int > friend class UserData_FieldAccessor_impl; // For conversions between static and dynamic number of fields
public:
    using FieldInfo = UserData_FieldAccessor_FieldInfo;
    using Shape_t = CellArray_shape;
    using FieldManager = FieldAccessor_FieldManager<MAX_FIELD_COUNT>;

    UserData_FieldAccessor_impl() = default;
    UserData_FieldAccessor_impl(const UserData_FieldAccessor_impl& ) = default;
    UserData_FieldAccessor_impl(UserData_FieldAccessor_impl& ) = default;
    UserData_FieldAccessor_impl& operator=(const UserData_FieldAccessor_impl& ) = default;
    UserData_FieldAccessor_impl& operator=(UserData_FieldAccessor_impl& ) = default;

    KOKKOS_INLINE_FUNCTION
    int nbFields() const
    {
        return fm_leaves.nbFields();
    }

    /***
     * Construct A FieldAccessor form UserData
     * @param fields_info is a list to map names to a VarIndex. Names must exist un 
     *                    UserData (+ intermediates if has_intermediates),
     *                /!\ must contain all VarIndex in [0,size] (no gaps)
     ***/
    UserData_FieldAccessor_impl(const UserData_Fields_Pdata& user_data, const std::vector<FieldInfo>& fields_info)
    :   shape( accessor_shape( user_data_getShape(user_data), fields_info.size() ) ),
        layout_leaves{
            .octStride=shape.bx*shape.by*shape.bz,
            .nbOcts=shape.nbOcts,
            .nbGhosts=shape.nbGhosts,
        },        
        fm_leaves( user_data, fields_info, false )
    {
        if constexpr (has_intermediates)
        {
            layout_intermediates = {
                .octStride=layout_leaves.octStride,
                .nbOcts=shape.nbIntermediateOcts,
                .nbGhosts=shape.nbIntermediateGhosts,
            };
            fm_intermediates = FieldManager( user_data, fields_info, true );
        }

        DYABLO_ASSERT_HOST_RELEASE( [&]()
        {
            // Offset of the last cell of the last octant (0 if there is no octant)
            auto compute_max_offset = [&]( const Layout& layout, bool isGhost, bool isIntermediate ) -> uint64_t
            {
                uint32_t nbOcts = isGhost ? layout.nbGhosts : layout.nbOcts;
                if( nbOcts == 0 )
                    return 0;
                uint32_t iOct_last = isGhost ? nbOcts-1 : layout.iOct_begin + nbOcts-1;
                uint32_t iCell_last = shape.bx*shape.by*shape.bz - 1;
                CellIndex iCell_max( {.iOct=iOct_last, .isGhost=isGhost, .isIntermediate=isIntermediate}, iCell_last, shape.bx, shape.by, shape.bz );
                return cell_offset<uint64_t>( iCell_max, layout );
            };

            uint64_t max_offset_locts   = compute_max_offset( layout_leaves, false, false );
            uint64_t max_offset_lghosts = compute_max_offset( layout_leaves, true,  false );
            uint64_t max_offset_iocts   = has_intermediates ? compute_max_offset( layout_intermediates, false, true ) : 0;
            uint64_t max_offset_ighosts = has_intermediates ? compute_max_offset( layout_intermediates, true,  true ) : 0;
            
            uint64_t max_offset = std::max( {max_offset_locts, max_offset_lghosts, max_offset_iocts, max_offset_ighosts} );
            
            return max_offset <= (uint64_t)std::numeric_limits<uint32_t>::max();
        }(), 
        "FieldAccessor uint32_t computation will overflow!" ); 
    }

    /**
     * Conversion from an accessor with a static number of fields to an accessor with a dynamic
     * number of fields (MAX_FIELD_COUNT == DYNAMIC_FIELD_COUNT) or a larger static MAX_FIELD_COUNT
     * To dynamic, copies field pointers to device : avoid in performance-critical loops
     **/
    template< int MAX_FIELD_COUNT_o >
    requires ( MAX_FIELD_COUNT_o >= 0 && ( MAX_FIELD_COUNT == DYNAMIC_FIELD_COUNT || MAX_FIELD_COUNT_o < MAX_FIELD_COUNT ) )
    UserData_FieldAccessor_impl(const UserData_FieldAccessor_impl<has_intermediates, MAX_FIELD_COUNT_o>& o)
        : shape( o.shape ),
          layout_leaves( o.layout_leaves ),
          fm_leaves( o.fm_leaves ),
          layout_intermediates( o.layout_intermediates )
    {
        if constexpr (has_intermediates)
            fm_intermediates = FieldManager( o.fm_intermediates );
    }

    /**
     * Conversion from an accessor with a dynamic number of fields (MAX_FIELD_COUNT_o == DYNAMIC_FIELD_COUNT) to an accessor
     * with a static number of fields
     * Checks (DYABLO_ASSERT_HOST_RELEASE) that the number of fields fits in MAX_FIELD_COUNT
     **/
    template< int MAX_FIELD_COUNT_o >
    requires ( MAX_FIELD_COUNT >= 0 && MAX_FIELD_COUNT_o == DYNAMIC_FIELD_COUNT )
    explicit UserData_FieldAccessor_impl(const UserData_FieldAccessor_impl<has_intermediates, MAX_FIELD_COUNT_o>& o)
        : shape( o.shape ),
          layout_leaves( o.layout_leaves ),
          fm_leaves( o.fm_leaves ),
          layout_intermediates( o.layout_intermediates )
    {
        if constexpr (has_intermediates)
            fm_intermediates = FieldManager( o.fm_intermediates );
    }

    /**
     * Accessor for all the fields of a CellArray : VarIndex i is field i of the array
     * With a static number of fields, checks (DYABLO_ASSERT_HOST_RELEASE) that the fields fit in MAX_FIELD_COUNT
     **/
    explicit UserData_FieldAccessor_impl(const CellArray_global_ghosted& U)
    requires ( !has_intermediates )
    : shape( U.getShape() ),
       layout_leaves{
            .octStride=shape.bx*shape.by*shape.bz*U.nbFields(),
            .nbOcts=shape.nbOcts,
            .nbGhosts=shape.nbGhosts,
        },
        fm_leaves( U._U )
    {}

    /**
     * Opaque position of a cell, from at(iCell) : resolves the cell once to access many fields with at(cell, var)
     * Only valid for the accessor that created it
     **/
    class CellHandle
    {
        friend UserData_FieldAccessor_impl;
        uint32_t offset = 0;
        bool is_intermediate = false;
    };

    KOKKOS_INLINE_FUNCTION
    CellHandle at( const CellIndex& iCell ) const
    {
        DYABLO_ASSERT_KOKKOS_DEBUG( has_intermediates || !iCell.iOct().isIntermediate, "Accessing intermediates in array without intermediates" );

        CellHandle cell;
        cell.is_intermediate = has_intermediates && iCell.iOct().isIntermediate;
        cell.offset = this->cell_offset( iCell, cell.is_intermediate ? this->layout_intermediates : this->layout_leaves );
        return cell;
    }

    KOKKOS_INLINE_FUNCTION
    real_t& at( const CellHandle& cell, VarIndex varindex ) const
    {
        auto& fm = cell.is_intermediate ? this->fm_intermediates
                                        : this->fm_leaves;
        return fm.get_ptr_device(varindex)[cell.offset];
    }

    template< typename ... VarIndex_s >
    KOKKOS_INLINE_FUNCTION
    decltype(auto) at( const CellIndex& iCell, VarIndex varindex_0, VarIndex_s... varindex_s) const
    {
        const CellHandle cell = this->at( iCell );
        auto value = [&]( VarIndex varindex ) -> real_t&
        {
            return this->at( cell, varindex );
        };

        if constexpr ( sizeof...(VarIndex_s) == 0 )
            return (value(varindex_0)); // Parenthesis are important here to keep real_t& reference
        else
            return dyablo_tuple_tie( value(varindex_0), value(varindex_s)... );
    }

    template< typename ... Int_t >
    KOKKOS_INLINE_FUNCTION
    decltype(auto) at_ivar( const CellIndex& iCell, int ivar0, Int_t... ivars) const
    {
        return at(iCell, ivar0, ivars...);
    }
    

    KOKKOS_INLINE_FUNCTION
    Shape_t getShape() const
    {
        DYABLO_ASSERT_KOKKOS_DEBUG( (int)shape.nbFields == this->nbFields(), "Internal error : wrong shape" );
        return shape;
    }

protected:
    /// Shape of an accessor with nbFields fields (no intermediates in accessors without intermediates)
    static Shape_t accessor_shape( Shape_t s, uint32_t nbFields )
    {
        s.nbFields = nbFields;
        if constexpr ( !has_intermediates )
        {
            s.nbIntermediateOcts = 0;
            s.nbIntermediateGhosts = 0;
        }
        return s;
    }

    Shape_t shape;
    
    using Layout = FieldAccessor_Layout;
    
    Layout layout_leaves;  
    FieldAccessor_FieldManager<MAX_FIELD_COUNT> fm_leaves;

    Layout layout_intermediates; 
    FieldAccessor_FieldManager<MAX_FIELD_COUNT> fm_intermediates;   

    /// Offset of iCell from the start of a field with this layout (ghosts are stored after local octants)
    template< typename index_t = uint32_t >
    KOKKOS_INLINE_FUNCTION
    static index_t cell_offset( const CellIndex& iCell, const Layout& layout )
    {
        uint32_t iOct = iCell.iOct().isGhost 
                        ? iCell.iOct().iOct + layout.nbOcts
                        : iCell.iOct().iOct - layout.iOct_begin;
        DYABLO_ASSERT_KOKKOS_DEBUG( iCell.iOct().isGhost || iOct < layout.nbOcts, "Octant is outside of array" );

        return (index_t)iOct * (index_t)layout.octStride + (index_t)iCell.iCell();
    }
};

/// Accessor with a dynamic number of fields : UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT> or UserData::FieldAccessor_fulltree_impl<DYNAMIC_FIELD_COUNT>
template< bool has_intermediates >
using FieldAccessor_dynamic = UserData_FieldAccessor_impl<has_intermediates, DYNAMIC_FIELD_COUNT>;

template< typename Array_t, bool has_intermediates >
inline constexpr bool converts_to_FieldAccessor_dynamic = std::is_constructible_v<FieldAccessor_dynamic<has_intermediates>, const Array_t&>;

} //namespace UserData_Impl

/**
 * Arrays that can be converted (explicitly or not) to an accessor with a dynamic number of fields :
 * UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT> or UserData::FieldAccessor_fulltree_impl<DYNAMIC_FIELD_COUNT>
 * (e.g. FieldAccessor_impl<N>, FieldAccessor_fulltree_impl<N>, CellArray_global_ghosted)
 **/
template< typename Array_t >
concept FieldAccessor_dynamic_convertible = UserData_Impl::converts_to_FieldAccessor_dynamic<Array_t, false>
                                         || UserData_Impl::converts_to_FieldAccessor_dynamic<Array_t, true>;

/// Accessor with a dynamic number of fields to convert Array_t to (with intermediates when possible)
template< FieldAccessor_dynamic_convertible Array_t >
using FieldAccessor_dynamic_t = UserData_Impl::FieldAccessor_dynamic< UserData_Impl::converts_to_FieldAccessor_dynamic<Array_t, true> >;

namespace UserData_Impl {

template< typename Array_t >
struct FieldAccessor_default_or_dynamic
{
    using type = FieldAccessor_dynamic_t<Array_t>;
};

template< bool has_intermediates, int MAX_FIELD_COUNT >
requires ( MAX_FIELD_COUNT >= 0 && MAX_FIELD_COUNT <= DEFAULT_MAX_FIELD_COUNT )
struct FieldAccessor_default_or_dynamic< UserData_FieldAccessor_impl<has_intermediates, MAX_FIELD_COUNT> >
{
    using type = UserData_FieldAccessor_impl<has_intermediates, DEFAULT_MAX_FIELD_COUNT>;
};

} //namespace UserData_Impl

/**
 * Accessor to convert Array_t to : the accessor with DEFAULT_MAX_FIELD_COUNT if Array_t is an
 * accessor with a static MAX_FIELD_COUNT <= DEFAULT_MAX_FIELD_COUNT, FieldAccessor_dynamic_t<Array_t> otherwise
 **/
template< FieldAccessor_dynamic_convertible Array_t >
using FieldAccessor_default_or_dynamic_t = typename UserData_Impl::FieldAccessor_default_or_dynamic< std::remove_cvref_t<Array_t> >::type;

} //namespace dyablo