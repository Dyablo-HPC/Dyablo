#include "FieldAccessor.h"

#include <map>
#include <sstream>
#include <vector>

#include "misc/Dyablo_assert.h"
#include "user_data/UserData.h"
#include "utils/config/ConfigMap.h"
#include "foreach_cell/ForeachCell.h"

namespace dyablo {

namespace UserData_Impl{

struct UserData_Fields_Pdata
{
public:
    using FieldView_t = UserData::FieldView_t;
    using Shape_t = UserData::Shape_t;

    UserData_Fields_Pdata( const UserData_Fields_Pdata& ) = default;
    UserData_Fields_Pdata( UserData_Fields_Pdata&& ) = default;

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
        }
    {}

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
                                std::map<std::string, FieldView_t>& fields,
                                ForeachCell& foreach_cell)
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
        
        std::string label = std::string("UserData_field_") + name;
        FieldView_t field_view(label, nbCellsPerOct, nbOcts_tot);

        fields[name] = field_view;
      }
    }

    /**
     * Add new fields with unique identifiers 
     * names should not be already present
     **/
    void new_fields( const std::set<std::string>& names)
    {
      new_fields_aux(names,getShape(),false,this->fields,this->foreach_cell);
    }

    void new_intermediate_fields( const std::set<std::string>& names)
    {
      new_fields_aux(names,getShape(),true,this->fields_intermediate,this->foreach_cell);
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

      this->fields[ dest ] = this->fields.at( src );
      this->fields.erase( src );
    }

    void delete_field( const std::string& name )
    {
      this->fields.erase( name );
    }

    void clear_intermediates()
    {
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

    /// Update shape to match updated AMRmesh, clear allocations
    void reshape()
    {
      DYABLO_ASSERT_HOST_RELEASE( 0 == this->nbFields_intermediates(), "UserData::reshape : Keeping intermediates between iterations is not supported yet" );

      this->shape.nbOcts = foreach_cell.get_amr_mesh().getNumOctants();
      this->shape.nbGhosts = foreach_cell.get_amr_mesh().getNumGhosts();
      this->shape.nbIntermediateOcts = foreach_cell.get_amr_mesh().getNumIntermediates();
      this->shape.nbIntermediateGhosts = foreach_cell.get_amr_mesh().getNumIntermediateGhosts();
      this->fields.clear();
      this->fields_intermediate.clear();
    }

    UserData_Fields_Pdata backup_and_reshape()
    {
      DYABLO_ASSERT_HOST_RELEASE( 0 == this->nbFields_intermediates(), "UserData::backup_and_reshape : Keeping intermediates between iterations is not supported yet" );

      UserData_Fields_Pdata pdata_old(std::move(*this));
      this->reshape();

      return pdata_old;
    }

    void exchange_loadbalance( const ViewCommunicator& ghost_comm )
    {
      UserData_Fields_Pdata pdata_old = this->backup_and_reshape();
      UserData_Fields_Pdata& pdata_new = *this;

      Shape_t shape_old = pdata_old.getShape();   
      Shape_t shape_new = pdata_new.getShape();

      uint32_t nbCellPerOct = shape_new.bx * shape_new.by * shape_new.bz;
      uint32_t nbOcts_total_new = shape_new.nbOcts + shape_new.nbGhosts;

      // Loadbalance fields one by one to avoid all old and new fields living in memory at the same time
      // TODO : batching
      for( auto& [name, view_old] : pdata_old.fields )
      {
        FieldView_t view_new( view_old.label(), nbCellPerOct, nbOcts_total_new );

        pdata_new.fields[name] = view_new;

        auto Uold = Kokkos::subview( view_old, Kokkos::ALL(), std::make_pair((uint32_t)0, shape_old.nbOcts) );
        auto Unew = Kokkos::subview( view_new, Kokkos::ALL(), std::make_pair((uint32_t)0, shape_new.nbOcts) );

        ghost_comm.exchange_ghosts<1>(Uold, Unew);

        view_old = FieldView_t(); // Deallocate old view before going to the next.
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
    
    using FieldMap_t =  std::map<std::string, FieldView_t>;
    FieldMap_t fields;
    FieldMap_t fields_intermediate;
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

void UserData::new_fields( const std::set<std::string>& names)
{
  this->fields.pdata->new_fields(names);
}

void UserData::new_intermediate_fields( const std::set<std::string>& names)
{
  this->fields.pdata->new_intermediate_fields(names);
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

