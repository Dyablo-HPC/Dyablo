#pragma once

#include <set>

#include "foreach_cell/ForeachCell.h"
#include "particles/ParticleArray.h"
#include "mpi/ViewCommunicator.h"
#include "user_data/FieldAccessor_impl.h"

namespace dyablo {

namespace UserData_Impl{
  struct UserData_Particles_Pdata;
  class UserData_ParticleAccessor;
  struct UserData_ParticleAccessor_AttributeInfo;
} //namespace UserData_Impl

class UserData;

namespace UserData_Impl{

/***
 * @brief Handle to temporary fields created by UserData::new_temporary_fields() : the fields are deleted when it is destroyed
 * The UserData must outlive the handle, the handle must outlive the accessors created with getAccessor()
 ***/
class UserData_TemporaryFields
{
public:
  /// Same as user_data.new_temporary_fields( prefix, nbFields )
  UserData_TemporaryFields( UserData& user_data, const std::string& prefix, int nbFields );
  UserData_TemporaryFields( UserData_TemporaryFields&& o );
  UserData_TemporaryFields( const UserData_TemporaryFields& ) = delete;
  UserData_TemporaryFields& operator=( const UserData_TemporaryFields& ) = delete;
  ~UserData_TemporaryFields();

  /// Delete the fields before the handle is destroyed. Accessors to these fields become invalid
  void free();

  /// Fields info to use with UserData::getAccessor() : field i has VarIndex i
  const std::vector<UserData_FieldAccessor_FieldInfo>& getFieldsInfo() const
  {
    return fields_info;
  }

  /// Accessor to all the temporary fields : field i has VarIndex i (defined after UserData)
  template< int MAX_FIELD_COUNT = DEFAULT_MAX_FIELD_COUNT >
  UserData_FieldAccessor_impl<false, MAX_FIELD_COUNT> getAccessor() const;

private:
  UserData* user_data;
  std::vector<UserData_FieldAccessor_FieldInfo> fields_info;
};

} //namespace UserData_Impl

class UserData
{
public:
  UserData( ForeachCell& foreach_cell, const ForeachParticle& foreach_particle )
  : fields(foreach_cell),
    particles(foreach_particle)
  {} 

  UserData( ConfigMap& configMap, ForeachCell& foreach_cell );
  
  UserData(UserData&&) = default;
  UserData& operator=(UserData&&) = default;

  //########################
  // Fields Management 
  //########################

  using Shape_t = ForeachCell::CellArray_global_ghosted::Shape_t;
  using FieldView_t = UserData_Impl::FieldView_t;
  using FieldAccessor_FieldInfo = UserData_Impl::UserData_FieldAccessor_FieldInfo;

  /***
   * @brief Shape of all fields in current UserData (block size, octant and ghost counts)
   ***/
  const Shape_t getShape() const;

  /***
   * @brief Add new fields with unique identifiers 
   * names should not be already present
   * If zero_init is false, new fields are left uninitialized
   * WARNING : Invalidates all field accessors
   ***/
  void new_fields( const std::set<std::string>& names, bool zero_init = true);

  /***
   * @brief Allocate intermediate octants for existing field
   * If zero_init is false, new fields are left uninitialized
   * WARNING : Invalidates all field accessors
   ***/
  void new_intermediate_fields(const std::set<std::string>& names, bool zero_init = true);

  /***
   * @brief Check if field exists
   ***/
  bool has_field(const std::string& name) const;

  /***
   * @brief Get identifier strings for all enabled fields
   ***/
  std::set<std::string> getEnabledFields() const;

  /***
   * @brief Get View associated with field name
   * Note : this creates a copy, you can't update fields that way
   ***/
  const ForeachCell::CellArray_global getFieldCopy(const std::string& name) const;

  /***
   * @brief Change name of a field from `src` to `dest`
   * NOTE : order of parameters is dest, src like in Kokkos deep_copy
   * WARNING : Invalidates all accessors containing the field previously named `dest`
   ***/
  void move_field( const std::string& dest, const std::string& src );

  /***
   * @brief Delete a field
   * WARNING : Invalidates all accessors containing this field
   ***/
  void delete_field( const std::string& name );

  /***
   * @brief Delete an intermediate field
   * WARNING : Invalidates all accessors containing this field
   ***/
  void clear_intermediates();

  void exchange_loadbalance( const ViewCommunicator& ghost_comm );

  /***
   * @brief Get the number of active fields in UserData
   ***/
  int nbFields() const;

  /***
   * @brief Highest number of fields that existed at the same time in this UserData and its backups (backup_and_reshape())
   * Use it to size batches of new fields : subtract nbFields() of this UserData and of its backups
   ***/
  uint32_t max_allocated_nbFields() const;

  template< int MAX_FIELD_COUNT > 
  using FieldAccessor_impl = UserData_Impl::UserData_FieldAccessor_impl<false, MAX_FIELD_COUNT>;
  using FieldAccessor = FieldAccessor_impl<DEFAULT_MAX_FIELD_COUNT>; /// FieldAccessor with only leaves
  using FieldAccessor_leaves = FieldAccessor; /// FieldAccessor with only leaves

  template< int MAX_FIELD_COUNT >
  using FieldAccessor_fulltree_impl = UserData_Impl::UserData_FieldAccessor_impl<true, MAX_FIELD_COUNT>;
  using FieldAccessor_fulltree = FieldAccessor_fulltree_impl<DEFAULT_MAX_FIELD_COUNT>; /// FieldAccessor with leaves and intermediates  
  using FieldAccessor_intermediates [[deprecated]] = FieldAccessor_fulltree; /// Replaced by FieldAccessor_fulltree

  /***
   * @brief create a FieldAccessor to access fields listed in `fields_info`
   * @param fields_info is a list to map names to a VarIndex. Names must exist in UserData
   *                /!\ must contain all VarIndex in [0,size] (no gaps) to avoid gaps, 
   *                be sure to create a dedicated VarIndex_* enum just for your Accessor 
   *                If possible, create an enum in the local context, right above your getAccessor call:
   *                ``` 
   *                enum VarIndex_Uin {Irho, Ivx};
   *                auto Uin = U.getAccessor( {{"rho", Irho_Uin}, {"vx", Ivx}} );
   *                ```
   * WARNING : Accessors don't own the fields. Do not use an accessor after its fields are deleted
   * or reallocated (delete_field(), move_field() onto it, clear_intermediates(), backup_and_reshape(), exchange_loadbalance())
   ***/
  template< int MAX_FIELD_COUNT = DEFAULT_MAX_FIELD_COUNT >
  FieldAccessor_impl<MAX_FIELD_COUNT> getAccessor( const std::vector<FieldAccessor_FieldInfo>& fields_info ) const
  {
    return FieldAccessor_impl<MAX_FIELD_COUNT>( *(this->fields.pdata), fields_info );
  }

  /***
   * Like getAccessor, but including intermediates. 
   * @copydoc getAccessor
   ***/
  template< int MAX_FIELD_COUNT = DEFAULT_MAX_FIELD_COUNT >
  FieldAccessor_fulltree_impl<MAX_FIELD_COUNT> getAccessor_fulltree( const std::vector<FieldAccessor_FieldInfo>& fields_info ) const
  {
    return FieldAccessor_fulltree_impl<MAX_FIELD_COUNT>( *(this->fields.pdata), fields_info );
  }

  /***
   * @copydoc getAccessor_fulltree
   * @note Deprecated : replaced by getAccessor_fulltree
   ***/
   [[deprecated]] FieldAccessor_fulltree getAccessor_intermediates( const std::vector<FieldAccessor_FieldInfo>& fields_info ) const;

  using TemporaryFields = UserData_Impl::UserData_TemporaryFields; /// Handle to temporary fields (see UserData_TemporaryFields)

  /***
   * @brief Add temporary fields named `prefix0`...`prefix<nbFields-1>`, deleted when the returned handle is destroyed
   ***/
  TemporaryFields new_temporary_fields( const std::string& prefix, int nbFields );

  /***
   * @brief Move all fields to a new UserData, then resize this UserData to the current AMR mesh
   * Current UserData has no fields after the call. Both UserData share the same particle arrays
   ***/
  UserData backup_and_reshape();

  /***
   * @brief Resize this UserData to the current AMR mesh. All fields are deleted, particles are not affected
   * WARNING : Invalidates all field accessors
   ***/
  void reshape();

  //########################
  // Particles Management 
  //########################

  /***
   * @brief Create a new particle array with `num_particles` particles
   ***/
  void new_ParticleArray( const std::string& name, uint32_t num_particles );

  /***
   * @brief Create a new attribute for particle array `array_name` (must exist)
   ***/
  void new_ParticleAttribute( const std::string& array_name, const std::string& attribute_name );

  /***
   * @brief Check if UserData contains a ParticleArray with this name
   ***/
  bool has_ParticleArray(const std::string& name) const;

  /***
   * @brief Check if ParticleArray `array_name` (must exist) has an attribute with this name
   ***/
  bool has_ParticleAttribute(const std::string& array_name, const std::string& attribute_name ) const;

  /***
   * @brief Get identifier strings for all enabled particle arrays
   ***/
  std::set<std::string> getEnabledParticleArrays() const;

  /***
   * @brief Get identifier strings for all enabled attributes of particle array `array_name`
   ***/
  std::set<std::string> getEnabledParticleAttributes( const std::string& array_name ) const;

  using ParticleArray_t = ParticleArray;
  /***
   * @brief Get particle array associated with name
   ***/
  ParticleArray_t getParticleArray( const std::string& array_name ) const;

  using ParticleAttribute_t = ParticleData;
  /***
   * @brief Get particle attribute `array_name`/`attribute_name`
   * Note : this will create a copy of the data, you can't modify attributes from there
   ***/
  ParticleAttribute_t getParticleAttribute( const std::string& array_name, const std::string& attribute_name ) const;
    
  /***
   * @brief Change name of particle attribute from `array_name`/`attr_src` to `array_name`/`attr_dest`
   * NOTE : order of parameters is dest, src like in Kokkos deep_copy
   * WARNING : Invalidates all accessors containing source attribute 
   ***/
  void move_ParticleAttribute( const std::string& array_name, const std::string& attr_dest, const std::string& attr_src );
   
  /***
   * @brief Delete attribte `array_name`/`attribute_name` from user data
   * WARNING : Invalidates all accessors containing this attribute
   ***/
  void delete_ParticleAttribute(const std::string& array_name, const std::string& attribute_name);
  
  using ParticleAccessor = UserData_Impl::UserData_ParticleAccessor; 
  using ParticleAccessor_AttributeInfo = UserData_Impl::UserData_ParticleAccessor_AttributeInfo;
  /***
   * @brief create a ParticleAccessor to access attributes listed in `attribute_info` from particle array `array_name`
   * NOTE : Accessors may be invalidated by some methods from UserData (e.g. deleting or moving an attribute or an array, reallocating, ...)
   * Do not keep invalidated accessors since live accessors may prevent Kokkos::View deallocation and create memory leaks
   ***/
  ParticleAccessor getParticleAccessor( const std::string& array_name, const std::vector<ParticleAccessor_AttributeInfo>& attribute_info ) const;
    
  /***
   * @brief Distribute position array and attributes for particle array `array_name`
   * WARNING : Invalidates all accessors containing this particle array
   ***/
  void distributeParticles( const std::string& array_name );
    
  void distributeAllParticles();

private:
  struct Fields
  {
    Fields(ForeachCell& foreach_cell);
    Fields(std::unique_ptr<UserData_Impl::UserData_Fields_Pdata> pdata);
    Fields(Fields&& fields);
    Fields& operator=(Fields&& fields);
    ~Fields();
    std::unique_ptr<UserData_Impl::UserData_Fields_Pdata> pdata;
  };
  Fields fields;
  struct Particles
  {
    Particles(const ForeachParticle& foreach_particle);
    Particles(const Particles& particles); /// Shares particle arrays
    Particles(Particles&& particles);
    Particles& operator=(Particles&& particles);
    ~Particles();
    std::unique_ptr<UserData_Impl::UserData_Particles_Pdata> pdata;
  };
  Particles particles;

  UserData( Fields&& fields, Particles&& particles );
};

template< int MAX_FIELD_COUNT >
UserData_Impl::UserData_FieldAccessor_impl<false, MAX_FIELD_COUNT> UserData_Impl::UserData_TemporaryFields::getAccessor() const
{
  DYABLO_ASSERT_HOST_RELEASE( user_data, "TemporaryFields::getAccessor() : fields were freed or moved" );
  return user_data->getAccessor<MAX_FIELD_COUNT>( fields_info );
}


} //namespace dyablo