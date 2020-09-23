/**
 * Defines the policy created to allow users ton inject new boundary conditions
 * \author Arnaud durocher
 * 
 * To define a new BoundaryPolicy_*, define a new class from this template : 
 * ```
 * class BoundaryPolicy_* : public BoundaryPolicy_impl<BoundaryPolicy_*t>
 * {
 * public:
 *     static void copyBoundaryCell( const CellCoord& cell, const CopyFaceBlockCellDataFunctor<BoundaryPolicy_*t>& d, DIR_ID dir, FACE_ID face)
 *     {
 *         // Your code Here
 *     }
 * }
 * 
 * ``` * 
 * Then register your policy in UserPolicies.cpp
 * ex:
 * ```
 * REGISTER_BOUNDARYPOLICY("default", BoundaryPolicy_default );
 * ```
 * 
 * (Definition of BoundaryPolicy_*::copyBoundaryCell() have to be included in BoundaryPolicy.h to be inlined in CopyFaceBlockCellDataFunctor)
 */

#pragma once

// utils block
#include "muscl_block/utils_block.h"
#include "muscl_block/CopyFaceBlockCellData.h"

namespace dyablo{
namespace muscl_block{

/**
 * Policy used to specify how boundary ghost cells must be filled
 * This is the base class for all user-defined BoundaryPolicies (but users should derive new policies from BoundaryPolicy_impl)
 * Actual policies must be implemented by users (see BoundaryPolicy_default for an example),
 **/
class BoundaryPolicy_Base{
public :
    /**
     * Name of the policy for debug print
     * This has to be declared in UserPolicies.cpp : https://stackoverflow.com/questions/8016780/undefined-reference-to-static-constexpr-char
     **/
    static constexpr char policy_name[] = "BoundaryPolicy";

    // Coordinates of the boundary cell to fill
    struct CellCoord{
        uint32_t iOct_local; //! Oct index in group
        coord_t coord_ghosted; //! Position in grid inside of local Oct (ghosted : (ghostWhidth,ghostWhidth) is grid corner))
    };

    virtual ~BoundaryPolicy_Base() = default;

    // Polymorphic method to call CopyFaceBlockCellDataFunctor<My_BoundaryPolicy>::apply()
    virtual void CopyFaceBlockCellDataFunctor_apply(
                    std::shared_ptr<AMRmesh> pmesh,
                    ConfigMap configMap, 
                    HydroParams params, 
                    id2index_t fm,
                    blockSize_t blockSizes,
                    uint32_t ghostWidth,
                    uint32_t nbOctsPerGroup,
                    DataArrayBlock U,
                    DataArrayBlock U_ghost,
                    DataArrayBlock Ugroup,
                    uint32_t iGroup,
                    FlagArrayBlock Interface_flags) const = 0;
};

/**
 * Base class for user defined BoundaryPolicy_*
 * Every BoundaryPolicy_* has to derive from this class (and not directly BoundaryPolicy_Base)
 **/
template< typename BoundaryPolicy >
class BoundaryPolicy_impl : public BoundaryPolicy_Base {
    virtual void CopyFaceBlockCellDataFunctor_apply(
                    std::shared_ptr<AMRmesh> pmesh,
                    ConfigMap configMap, 
                    HydroParams params, 
                    id2index_t fm,
                    blockSize_t blockSizes,
                    uint32_t ghostWidth,
                    uint32_t nbOctsPerGroup,
                    DataArrayBlock U,
                    DataArrayBlock U_ghost,
                    DataArrayBlock Ugroup,
                    uint32_t iGroup,
                    FlagArrayBlock Interface_flags) const override
    {
        CopyFaceBlockCellDataFunctor<BoundaryPolicy>::apply(
                                pmesh,
                                configMap,
                                params,
                                fm,
                                blockSizes, 
                                ghostWidth,
                                nbOctsPerGroup,
                                U,
                                U_ghost,
                                Ugroup,
                                iGroup,
                                Interface_flags,
                                *static_cast<const BoundaryPolicy*>(this));
    }

    /**
     * Fill value of boundary cell pointed by `cell`
     * \param cell boundary cell to fill : must be outside of physical domain
     * \param d solver data used, containing data such as fields to update, physical dimensions of the domain, and the AMR tree (, etc.). 
     *          This is the fonctor calling this policy. (In this case an instance of CopyFaceBlockCellDataFunctor<BoundaryPolicy>)
     * 
     * This method is called inside CopyFaceBlockCellDataFunctor<...>::operator() to fill a boundary cell
     * This method has to be implemented by user defined BoundaryPolicy_*
     * \note be careful : it is not virtual, so nothing guarantees that this function and BoundaryPolicy_*::copyBoundaryCell have the same prototype
     **/
    void copyBoundaryCell( const CellCoord& cell, const CopyFaceBlockCellDataFunctor<BoundaryPolicy>& d, DIR_ID dir, FACE_ID face) const;
};

/**
 * Default boundary conditions : reflective or absorbing
 **/
class BoundaryPolicy_default : public BoundaryPolicy_impl<BoundaryPolicy_default>
{
    BoundaryConditionType boundary_type_xmin;
    BoundaryConditionType boundary_type_xmax;
    BoundaryConditionType boundary_type_ymin;
    BoundaryConditionType boundary_type_ymax;
    BoundaryConditionType boundary_type_zmin;
    BoundaryConditionType boundary_type_zmax;    

public:
    BoundaryPolicy_default(const ConfigMap& configMap)
    {
        boundary_type_xmin  = static_cast<BoundaryConditionType>(configMap.getInteger("mesh","boundary_type_xmin", BC_ABSORBING));
        boundary_type_xmax  = static_cast<BoundaryConditionType>(configMap.getInteger("mesh","boundary_type_xmax", BC_ABSORBING));
        boundary_type_ymin  = static_cast<BoundaryConditionType>(configMap.getInteger("mesh","boundary_type_ymin", BC_ABSORBING));
        boundary_type_ymax  = static_cast<BoundaryConditionType>(configMap.getInteger("mesh","boundary_type_ymax", BC_ABSORBING));
        boundary_type_zmin  = static_cast<BoundaryConditionType>(configMap.getInteger("mesh","boundary_type_zmin", BC_ABSORBING));
        boundary_type_zmax  = static_cast<BoundaryConditionType>(configMap.getInteger("mesh","boundary_type_zmax", BC_ABSORBING));
    }

    void copyBoundaryCell( const CellCoord& cell, const CopyFaceBlockCellDataFunctor<BoundaryPolicy_default>& d, DIR_ID dir, FACE_ID face) const
    {
        const uint32_t iOct_local = cell.iOct_local;

        const int &bx = d.blockSizes[IX];
        const int &by = d.blockSizes[IY];
        const uint32_t ghostWidth = d.ghostWidth;
        bool copy_gravity = d.copy_gravity;
        const id2index_t& fm = d.fm;
        const DataArrayBlock& Ugroup = d.Ugroup;
        
        // compute corresponding index in the ghosted block (current octant) 
        uint32_t index_cur = cell.coord_ghosted[IX] + (bx+2*ghostWidth)*cell.coord_ghosted[IY];

        // normal momentum sign
        real_t sign_u = 1.0;
        real_t sign_v = 1.0;
        //real_t sign_w = 1.0;

        coord_t coord_in = {cell.coord_ghosted[IX],
                            cell.coord_ghosted[IY],
                            0};

        // absorbing border : we just copy/mirror data 
        // from the last inner cells into ghost cells
        if ((boundary_type_xmin == BC_ABSORBING and face == FACE_LEFT) or
            (boundary_type_xmax == BC_ABSORBING and face == FACE_RIGHT) or
            (boundary_type_ymin == BC_ABSORBING and face == FACE_LEFT) or
            (boundary_type_ymax == BC_ABSORBING and face == FACE_RIGHT) ) 
        {

            if (dir == DIR_X and face == FACE_LEFT)
            coord_in[IX] = ghostWidth;
            if (dir == DIR_X and face == FACE_RIGHT)
            coord_in[IX] = bx + ghostWidth - 1;
            if (dir == DIR_Y and face == FACE_LEFT)
            coord_in[IY] = ghostWidth;
            if (dir == DIR_Y and face == FACE_RIGHT)
            coord_in[IY] = by + ghostWidth - 1;
        } // end ABSORBING


        // reflecting border : we just copy/mirror data 
        // from inner cells into ghost cells, and invert
        // normal momentum
        if ((boundary_type_xmin == BC_REFLECTING and face == FACE_LEFT) or
            (boundary_type_xmax == BC_REFLECTING and face == FACE_RIGHT) or
            (boundary_type_ymin == BC_REFLECTING and face == FACE_LEFT) or
            (boundary_type_ymax == BC_REFLECTING and face == FACE_RIGHT) ) 
        {

            if (dir == DIR_X and face == FACE_LEFT) {
            coord_in[IX] = 2 * ghostWidth - 1 - cell.coord_ghosted[IX];
            sign_u = -1.0;
            }
            if (dir == DIR_X and face == FACE_RIGHT) {
            coord_in[IX] = 2 * bx + 2 * ghostWidth - 1 - cell.coord_ghosted[IX];
            sign_u = -1.0;
            }
            if (dir == DIR_Y and face == FACE_LEFT) {
            coord_in[IY] = 2 * ghostWidth - 1 - cell.coord_ghosted[IY];
            sign_v = -1.0;
            }
            if (dir == DIR_Y and face == FACE_RIGHT) {
            coord_in[IY] = 2 * by + 2 * ghostWidth - 1 - cell.coord_ghosted[IY];
            sign_v = -1.0;
            }
        } // end REFLECTING

        // version 2 : use array Ugroup and
        // assume inner cells have already been copied 
        uint32_t index = coord_in[IX] + (bx+2*ghostWidth)*coord_in[IY];
        Ugroup(index_cur, fm[ID], iOct_local) = Ugroup(index, fm[ID], iOct_local);
        Ugroup(index_cur, fm[IP], iOct_local) = Ugroup(index, fm[IP], iOct_local);
        Ugroup(index_cur, fm[IU], iOct_local) = Ugroup(index, fm[IU], iOct_local) * sign_u;
        Ugroup(index_cur, fm[IV], iOct_local) = Ugroup(index, fm[IV], iOct_local) * sign_v;

        if (copy_gravity) {
            Ugroup(index_cur, fm[IGX], iOct_local) = Ugroup(index, fm[IGX], iOct_local);
            Ugroup(index_cur, fm[IGY], iOct_local) = Ugroup(index, fm[IGY], iOct_local);
        } // end if copy
    }
};


} //namespace dyablo
} //namespace muscl_block