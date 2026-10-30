#include "FieldAccessor.h"

#include <algorithm>
#include <map>
#include <memory>
#include <sstream>
#include <utility>
#include <vector>

#include "misc/Dyablo_assert.h"
#include "user_data/FieldAccessor_impl.h"
#include "user_data/UserData.h"
#include "utils/config/ConfigMap.h"
#include "foreach_cell/ForeachCell.h"

namespace dyablo {

namespace UserData_Impl{

/**
 * Recycles field allocations from deleted fields to new fields.
 * A backup (backup_and_reshape()) shares the pool of the new UserData : it doesn't allocate,
 * but the old fields it releases (remap, load balancing) are reused for the new fields.
 * Only views that fit the current target size (set by reshape()) are kept, others are deallocated.
 * Also counts the views in use (acquired and not released yet) and the highwater of this count.
 **/
class FieldPool
{
public:
    /// Set the size of the views to keep, deallocate views that don't fit anymore
    void set_target( uint32_t nbCellsPerOct, uint32_t nbOcts_tot )
    {
      this->nbCellsPerOct = nbCellsPerOct;
      this->nbOcts_tot = nbOcts_tot;
      std::erase_if( views, [&](const FieldView_t& v){ return !fits_target(v); } );
    }

    /// Get a view with at least nbOcts_tot octants (recycled when possible), 0-initialized if zero_init
    FieldView_t acquire( const std::string& label, uint32_t nbCellsPerOct, uint32_t nbOcts_tot, bool zero_init )
    {
      nb_in_use++;
      nb_in_use_highwater = std::max( nb_in_use_highwater, nb_in_use );

      auto it = std::find_if( views.begin(), views.end(), [&](const FieldView_t& v){
        return v.extent(0) == nbCellsPerOct
            && v.extent(1) >= nbOcts_tot
            && v.use_count() == 1; // Don't recycle views still referenced elsewhere
      });

      if( it == views.end() )
      {
        // ~5% overallocation so that views can be recycled when the mesh grows slightly
        uint32_t nbOcts_alloc = nbOcts_tot + nbOcts_tot/20 + 1;
        if( zero_init )
          return FieldView_t( Kokkos::view_alloc(label, Kokkos::DefaultExecutionSpace()), nbCellsPerOct, nbOcts_alloc );
        else
          return FieldView_t( Kokkos::view_alloc(label, Kokkos::WithoutInitializing), nbCellsPerOct, nbOcts_alloc );
      }

      FieldView_t res = *it;
      views.erase(it);
      if(zero_init)
        Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), res, 0);
      return res;
    }

    /// Give back a view from acquire() that is not used anymore. It is deallocated if it doesn't fit the current target.
    void release( const FieldView_t& view )
    {
      DYABLO_ASSERT_HOST_DEBUG( nb_in_use > 0, "FieldPool::release() : more views released than acquired" );
      nb_in_use--;

      if( fits_target(view) )
        views.push_back(view);
    }

    /// Highest number of views in use at the same time
    uint32_t get_nb_in_use_highwater() const
    {
      return nb_in_use_highwater;
    }

private:
    bool fits_target( const FieldView_t& v ) const
    {
      return v.extent(0) == nbCellsPerOct
          && v.extent(1) >= nbOcts_tot
          && v.extent(1) <= nbOcts_tot + nbOcts_tot/4 + 1; // Don't keep views that waste too much memory
    }

    uint32_t nbCellsPerOct = 0;
    uint32_t nbOcts_tot = 0;
    std::vector<FieldView_t> views;
    uint32_t nb_in_use = 0;
    uint32_t nb_in_use_highwater = 0;
};

struct UserData_Fields_Pdata
{
public:
    using FieldView_t = UserData::FieldView_t;
    using Shape_t = UserData::Shape_t;
private:
    using FieldMap_t =  std::map<std::string, FieldView_t>;

public:
    UserData_Fields_Pdata( const UserData_Fields_Pdata& ) = delete; // Copies would share fields and release them twice
    UserData_Fields_Pdata( UserData_Fields_Pdata&& ) = default;

    ~UserData_Fields_Pdata()
    {
      // Release remaining fields to keep the pool's count of views in use right (pools are null when moved-from)
      if( this->pool_leaves )
        for( const auto& [name, view] : this->fields )
          this->pool_leaves->release( view );
      if( this->pool_intermediates )
        for( const auto& [name, view] : this->fields_intermediate )
          this->pool_intermediates->release( view );
    }

    UserData_Fields_Pdata( ForeachCell& foreach_cell )
    :   foreach_cell(foreach_cell),
        shape {
          .bx = foreach_cell.blockSize()[IX],
          .by = foreach_cell.blockSize()[IY],
          .bz = foreach_cell.blockSize()[IZ],
          .nbFields = 0, /// This is never updated, do not use! (getShape() returns a copy with the right count)
          .nbOcts = foreach_cell.get_amr_mesh().getNumOctants(),
          .nbGhosts = foreach_cell.get_amr_mesh().getNumGhosts(),
          .nbIntermediateOcts = foreach_cell.get_amr_mesh().getNumIntermediates(),
          .nbIntermediateGhosts = foreach_cell.get_amr_mesh().getNumIntermediateGhosts(),
        },
        pool_leaves( std::make_shared<FieldPool>() ),
        pool_intermediates( std::make_shared<FieldPool>() )
    {
      update_pool_targets();
    }

    /// Shape of all fields, nbFields is the number of leaf fields
    const Shape_t getShape() const
    {
      Shape_t res = this->shape;
      res.nbFields = this->nbFields();
      return res;
    }

    static void new_fields_aux( const std::set<std::string>& names,
                                const Shape_t& shape,
                                bool intermediates,
                                FieldMap_t& fields,
                                FieldPool& pool,
                                ForeachCell& foreach_cell,
                                bool zero_init)
    {
      {
        const AMRmesh& mesh = foreach_cell.get_amr_mesh();
        uint32_t nbOcts      = intermediates ? shape.nbIntermediateOcts   : shape.nbOcts;
        uint32_t nbGhosts    = intermediates ? shape.nbIntermediateGhosts : shape.nbGhosts;
        uint32_t nbOcts_mesh   = intermediates ? mesh.getNumIntermediates()      : mesh.getNumOctants();
        uint32_t nbGhosts_mesh = intermediates ? mesh.getNumIntermediateGhosts() : mesh.getNumGhosts();
        DYABLO_ASSERT_HOST_RELEASE( nbOcts == nbOcts_mesh && nbGhosts == nbGhosts_mesh,
          "UserData_fields::new_fields() - UserData size doesn't match AMR mesh ("
          << nbOcts << "+" << nbGhosts << " octants, mesh has " << nbOcts_mesh << "+" << nbGhosts_mesh
          << ") : call UserData::reshape() after modifying the mesh" );
      }

      uint32_t nbOcts_tot = intermediates ? shape.nbIntermediateOcts + shape.nbIntermediateGhosts
                                          : shape.nbOcts + shape.nbGhosts;
      uint32_t nbCellsPerOct = shape.bx*shape.by*shape.bz;

      for( const std::string& name : names )
      {
        DYABLO_ASSERT_HOST_RELEASE( !fields.contains(name), "UserData_fields::new_fields() - field already exists : " << name );

        fields[name] = pool.acquire( "UserData_field", nbCellsPerOct, nbOcts_tot, zero_init );
      }
    }

    /**
     * Add new fields with unique identifiers 
     * names should not be already present
     **/
    void new_fields( const std::set<std::string>& names, bool zero_init)
    {
      new_fields_aux(names,getShape(),false,this->fields,*this->pool_leaves,this->foreach_cell, zero_init);
    }

    void new_intermediate_fields( const std::set<std::string>& names, bool zero_init)
    {
      new_fields_aux(names,getShape(),true,this->fields_intermediate,*this->pool_intermediates,this->foreach_cell, zero_init);
    }

    /// Check if field exists
    bool has_field(const std::string& name) const
    {
      return this->fields.contains(name);
    }

    /// Check if field exists
    bool has_intermediate_field(const std::string& name) const
    {
      return this->fields_intermediate.contains(name);
    }

    std::set<std::string> getEnabledFields() const
    {
        std::set<std::string> res;
        for( const auto& p : this->fields )
        {
            res.insert( p.first );
        }
        return res;
    } 
    
    // Get View associated with field name
    const ForeachCell::CellArray_global getFieldCopy(const std::string& name) const
    {
      if( !this->has_field(name)  )
        throw std::runtime_error(std::string("UserData_fields::getFieldCopy() - field doesn't exist : ") + name);
      
      ForeachCell::CellArray_global::Shape_t shape{this->getShape().bx, this->getShape().by, this->getShape().bz, 1, this->getShape().nbOcts};
      ForeachCell::CellArray_global res( name+"_copy", shape);

      const auto& field_view = this->fields.at(name);

      Kokkos::deep_copy( 
        Kokkos::subview( res.subview_U(), Kokkos::ALL(), 0, Kokkos::ALL() ),
        Kokkos::subview( field_view, Kokkos::ALL(), std::make_pair((uint32_t)0, shape.nbOcts) ) // Without ghosts
      );

      return res;
    }

    /// Change field name from src to dest. If dest already exist it is replaced
    void move_field( const std::string& dest, const std::string& src )
    {
      DYABLO_ASSERT_HOST_RELEASE( this->has_field(src), "UserData_fields::move_field() - field doesn't exist : " << src);

      if( dest == src )
        return;
      if( this->has_field(dest) )
        this->delete_field(dest);

      this->fields[ dest ] = this->fields.at( src );
      this->fields.erase(src);
    }

    void delete_field( const std::string& name )
    {
      DYABLO_ASSERT_HOST_RELEASE( this->has_field(name), "UserData_fields::delete_field() - field doesn't exist : " << name);

      auto& field = this->fields.at(name);
      this->pool_leaves->release(field);
      this->fields.erase(name);
    }

    void clear_intermediates()
    {
      for( const auto& [name, view] : this->fields_intermediate )
        this->pool_intermediates->release( view );
      this->fields_intermediate.clear();
    }

    /// Get the number of active fields in UserData_fields
    int nbFields() const
    {
      return this->fields.size();
    }

    int nbFields_intermediates() const
    {
      return this->fields_intermediate.size();
    }

    uint32_t max_allocated_nbFields() const
    {
      return this->pool_leaves->get_nb_in_use_highwater();
    }

    /// Update shape to match updated AMRmesh, clear allocations
    void reshape()
    {
      DYABLO_ASSERT_HOST_RELEASE( 0 == this->nbFields_intermediates(), "UserData::reshape : Keeping intermediates between iterations is not supported yet" );

      this->shape.nbOcts = foreach_cell.get_amr_mesh().getNumOctants();
      this->shape.nbGhosts = foreach_cell.get_amr_mesh().getNumGhosts();
      this->shape.nbIntermediateOcts = foreach_cell.get_amr_mesh().getNumIntermediates();
      this->shape.nbIntermediateGhosts = foreach_cell.get_amr_mesh().getNumIntermediateGhosts();
      update_pool_targets();

      for( const auto& [name, view] : this->fields )
        this->pool_leaves->release( view );
      this->fields.clear();
      this->fields_intermediate.clear();
    }

    UserData_Fields_Pdata backup_and_reshape()
    {
      DYABLO_ASSERT_HOST_RELEASE( 0 == this->nbFields_intermediates(), "UserData::backup_and_reshape : Keeping intermediates between iterations is not supported yet" );

      UserData_Fields_Pdata pdata_old(std::move(*this));
      // Moved-from maps are unspecified : make sure reshape() doesn't release fields now owned by the backup
      this->fields.clear();
      this->fields_intermediate.clear();
      // Backup only releases into the pools : old fields it deletes are recycled for the new fields if they fit the new shape
      this->pool_leaves = pdata_old.pool_leaves;
      this->pool_intermediates = pdata_old.pool_intermediates;
      this->reshape();

      return pdata_old;
    }

    void exchange_loadbalance( const ViewCommunicator& ghost_comm )
    {
      UserData_Fields_Pdata pdata_old = this->backup_and_reshape();
      UserData_Fields_Pdata& pdata_new = *this;

      Shape_t shape_old = pdata_old.getShape();   
      Shape_t shape_new = pdata_new.getShape();

      // Loadbalance fields one by one to avoid all old and new fields living in memory at the same time
      while( !pdata_old.fields.empty() )
      {
        // Old field is removed from pdata_old so that it is not released again when pdata_old is destroyed
        auto node_old = pdata_old.fields.extract( pdata_old.fields.begin() );
        const std::string& name = node_old.key();
        FieldView_t& view_old = node_old.mapped();

        this->new_fields({name}, false);
        FieldView_t& view_new = this->fields.at( name );

        {
          auto Uold = Kokkos::subview( view_old, Kokkos::ALL(), std::make_pair((uint32_t)0, shape_old.nbOcts) );
          auto Unew = Kokkos::subview( view_new, Kokkos::ALL(), std::make_pair((uint32_t)0, shape_new.nbOcts) );

          ghost_comm.exchange_ghosts<1>(Uold, Unew);
        }

        // Recycle old view for the next field (or deallocate it if it doesn't fit the new shape)
        pdata_old.pool_leaves->release( view_old );
      }
    }

    UserData::FieldAccessor getAccessor( const std::vector<UserData::FieldAccessor_FieldInfo>& fields_info ) const
    {
      return UserData::FieldAccessor(*this, fields_info);
    }

    UserData::FieldAccessor_fulltree getAccessor_fulltree( const std::vector<UserData::FieldAccessor_FieldInfo>& fields_info ) const
    {
      return UserData::FieldAccessor_fulltree(*this, fields_info);
    }



//private:
    ForeachCell& foreach_cell;

    Shape_t shape; /// nbFields is not updated, use getShape()
    
    FieldMap_t fields;
    FieldMap_t fields_intermediate;

    std::shared_ptr<FieldPool> pool_leaves;
    std::shared_ptr<FieldPool> pool_intermediates;

private:
    void update_pool_targets()
    {
      uint32_t nbCellsPerOct = shape.bx*shape.by*shape.bz;
      this->pool_leaves->set_target( nbCellsPerOct, shape.nbOcts + shape.nbGhosts );
      this->pool_intermediates->set_target( nbCellsPerOct, shape.nbIntermediateOcts + shape.nbIntermediateGhosts );
    }
};

} //namespace UserData_Impl

namespace {

using Pdata = UserData_Impl::UserData_Fields_Pdata;
using FieldView_t = UserData::FieldView_t;

}

UserData::Fields::Fields(ForeachCell& foreach_cell)
  : pdata( std::make_unique<Pdata>(foreach_cell) )
{}

UserData::Fields::Fields(std::unique_ptr<Pdata> pdata)
  : pdata( std::move(pdata) )
{}

UserData::Fields::Fields(Fields&& fields) = default;

UserData::Fields& UserData::Fields::operator=(Fields&& fields) = default;

UserData::Fields::~Fields()
{}

const UserData::Shape_t UserData::getShape() const
{
  return this->fields.pdata->getShape();
}

void UserData::new_fields( const std::set<std::string>& names, bool zero_init)
{
  this->fields.pdata->new_fields(names, zero_init);
}

void UserData::new_intermediate_fields( const std::set<std::string>& names, bool zero_init)
{
  this->fields.pdata->new_intermediate_fields(names, zero_init);
}

bool UserData::has_field(const std::string& name) const
{
  return this->fields.pdata->has_field(name);
}

std::set<std::string> UserData::getEnabledFields() const
{
  return this->fields.pdata->getEnabledFields();
}

const ForeachCell::CellArray_global UserData::getFieldCopy(const std::string& name) const
{
  return this->fields.pdata->getFieldCopy(name);
}

void UserData::move_field( const std::string& dest, const std::string& src )
{
  this->fields.pdata->move_field(dest, src);
}

void UserData::delete_field( const std::string& name )
{
  this->fields.pdata->delete_field(name);
}

UserData_Impl::UserData_TemporaryFields::UserData_TemporaryFields( UserData& user_data, const std::string& prefix, int nbFields )
  : user_data( &user_data )
{
  std::set<std::string> names;
  for( int i=0; i<nbFields; i++ )
  {
    std::string name = prefix + std::to_string(i);
    fields_info.push_back( {name, i} );
    names.insert( name );
  }
  user_data.new_fields( names );
}

UserData_Impl::UserData_TemporaryFields::UserData_TemporaryFields( UserData_TemporaryFields&& o )
  : user_data( std::exchange(o.user_data, nullptr) ),
    fields_info( std::move(o.fields_info) )
{}

UserData_Impl::UserData_TemporaryFields::~UserData_TemporaryFields()
{
  this->free();
}

void UserData_Impl::UserData_TemporaryFields::free()
{
  if( !user_data )
    return; // Already freed, or moved
  for( const auto& [name, id] : fields_info )
    user_data->delete_field(name);
  user_data = nullptr;
  fields_info.clear();
}

UserData::TemporaryFields UserData::new_temporary_fields( const std::string& prefix, int nbFields )
{
  return TemporaryFields( *this, prefix, nbFields );
}

void UserData::clear_intermediates()
{
  this->fields.pdata->clear_intermediates();
}

void UserData::exchange_loadbalance( const ViewCommunicator& ghost_comm )
{
  this->fields.pdata->exchange_loadbalance(ghost_comm);
}

int UserData::nbFields() const
{
  return this->fields.pdata->nbFields();
}

uint32_t UserData::max_allocated_nbFields() const
{
  return this->fields.pdata->max_allocated_nbFields();
}

UserData UserData::backup_and_reshape()
{
  Fields fields_old( std::make_unique<Pdata>( this->fields.pdata->backup_and_reshape() ) );

  return UserData( std::move(fields_old), Particles(this->particles) );
}

void UserData::reshape()
{
  this->fields.pdata->reshape();
}

[[deprecated]] UserData::FieldAccessor_fulltree UserData::getAccessor_intermediates( const std::vector<UserData::FieldAccessor_FieldInfo>& fields_info ) const
{
  return getAccessor_fulltree(fields_info);
}

namespace UserData_Impl {

using FieldInfo = UserData_FieldAccessor_FieldInfo;

const UserData::Shape_t& user_data_getShape( const UserData_Fields_Pdata& user_data )
{
  return user_data.shape;
}

const std::map<std::string, UserData::FieldView_t>& user_data_getMap( const UserData_Fields_Pdata& user_data, bool intermediate )
{
  return intermediate ? user_data.fields_intermediate : user_data.fields;
}


} // namespace UserData_Impl
} // namespace dyablo

