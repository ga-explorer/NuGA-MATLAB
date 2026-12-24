classdef CanonicalCGaBladeComponents < nuga.geometry.CGaBladeComponents
    %CANONICALCGABLADECOMPONENTS Components of a nuga.geometry.CanonicalCGaGeometricSpace blade.
    %   Port of nuga.geometry.cga_components.CanonicalCGaBladeComponents: no members beyond
    %   nuga.geometry.CGaBladeComponents; the factories are redeclared so they return this class
    %   (Python classmethods build cls(...)).
    %
    %   c = nuga.geometry.CanonicalCGaBladeComponents(cgaSpace, kind, subspaceBase, isAttitude, center, squaredRadius)

    methods
        function obj = CanonicalCGaBladeComponents(varargin)
            %CANONICALCGABLADECOMPONENTS Components of a CGA blade (see nuga.geometry.CGaBladeComponents).
            obj@nuga.geometry.CGaBladeComponents(varargin{:});
        end
    end

    methods (Static)
        function c = directionFromAttitude(cgaSpace, subspaceBase)
            %DIRECTIONFROMATTITUDE Direction components from its weighted attitude.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CanonicalCGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.DIRECTION, subspaceBase, true, zeros(cgaSpace.EuclideanSpaceBase.Dimensions, 1), 0.0);
        end

        function c = directionFromNormal(cgaSpace, subspaceBase)
            %DIRECTIONFROMNORMAL Direction components from its weighted normal.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CanonicalCGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.DIRECTION, subspaceBase, false, zeros(cgaSpace.EuclideanSpaceBase.Dimensions, 1), 0.0);
        end

        function c = flatFromAttitude(cgaSpace, subspaceBase, center)
            %FLATFROMATTITUDE Flat components from its weighted attitude and a point.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CanonicalCGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.FLAT, subspaceBase, true, center, 0.0);
        end

        function c = flatFromNormal(cgaSpace, subspaceBase, center)
            %FLATFROMNORMAL Flat components from its weighted normal and a point.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CanonicalCGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.FLAT, subspaceBase, false, center, 0.0);
        end

        function c = tangentFromAttitude(cgaSpace, subspaceBase, center)
            %TANGENTFROMATTITUDE Tangent components from its weighted attitude and its point.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CanonicalCGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.TANGENT, subspaceBase, true, center, 0.0);
        end

        function c = tangentFromNormal(cgaSpace, subspaceBase, center)
            %TANGENTFROMNORMAL Tangent components from its weighted normal and its point.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CanonicalCGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.TANGENT, subspaceBase, false, center, 0.0);
        end

        function c = roundFromAttitude(cgaSpace, subspaceBase, center, squaredRadius)
            %ROUNDFROMATTITUDE Round components from its weighted attitude, centre and squared radius.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CanonicalCGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.ROUND, subspaceBase, true, center, squaredRadius);
        end

        function c = roundFromNormal(cgaSpace, subspaceBase, center, squaredRadius)
            %ROUNDFROMNORMAL Round components from its weighted normal, centre and squared radius.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CanonicalCGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.ROUND, subspaceBase, false, center, squaredRadius);
        end
    end
end
