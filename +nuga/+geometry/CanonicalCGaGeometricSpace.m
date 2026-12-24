classdef CanonicalCGaGeometricSpace < nuga.geometry.CGaGeometricSpaceCore
    %CANONICALCGAGEOMETRICSPACE CGA encoder/decoder over nuga.CanonicalQuadraticSpace.minkowski(n + 2).
    %   Port of nuga.geometry.canonical_cga.CanonicalCGaGeometricSpace: conformal geometric
    %   algebra over the diagonal Minkowski space (e_1, ..., e_n, e_+, e_-), with
    %   e_o = (e_- - e_+)/2 and e_inf = e_+ + e_-. It encodes and decodes CGA blades (OPNS
    %   and IPNS: directions, flats, tangents, rounds), builds CGA versors (translations,
    %   rotations, dilations, transversions, reflections, motors) as nuga.CanonicalSimilitude
    %   objects, and decodes blades into nuga.geometry.CanonicalCGaBladeComponents. Every
    %   member is inherited from nuga.geometry.CGaGeometricSpaceCore.
    %
    %   cga = nuga.geometry.CanonicalCGaGeometricSpace.create(3);
    %   p = cga.point([1; 2; 3]);
    %   s = cga.ipnsHyperSphere([0; 0; 0], 4.0);
    %   c = cga.decodeIpnsBlade(s);
    %
    %   g = nuga.geometry.CanonicalCGaGeometricSpace(minkowskiSpaceBase, euclideanSpaceBase)

    methods (Static)
        function g = create(base, euclideanSpaceBase)
            %CREATE create(n), create(euclideanSpace), create(minkowskiSpace) or create(minkowski, euclidean).
            if nargin < 1
                base = [];
            end
            if nargin < 2
                euclideanSpaceBase = [];
            end
            if isnumeric(base) && isscalar(base) && base ~= fix(base)
                % Python: a float is not an int, and float has no attribute dimensions
                error('nuga:AttributeError', '''float'' object has no attribute ''dimensions''');
            end
            if isnumeric(base) && isscalar(base)
                g = nuga.geometry.CanonicalCGaGeometricSpace(nuga.CanonicalQuadraticSpace.minkowski(double(base) + 2), ...
                    nuga.EuclideanQuadraticSpace.euclidean(double(base)));
                return;
            end
            if isa(base, 'nuga.EuclideanQuadraticSpace')
                g = nuga.geometry.CanonicalCGaGeometricSpace(nuga.CanonicalQuadraticSpace.minkowski(base.Dimensions + 2), base);
                return;
            end
            if isempty(base)
                % Python: None.dimensions
                error('nuga:AttributeError', '''NoneType'' object has no attribute ''dimensions''');
            end
            if isempty(euclideanSpaceBase)
                euclideanSpaceBase = nuga.EuclideanQuadraticSpace.euclidean(base.Dimensions - 2);
            end
            g = nuga.geometry.CanonicalCGaGeometricSpace(base, euclideanSpaceBase);
        end
    end

    methods
        function obj = CanonicalCGaGeometricSpace(varargin)
            %CANONICALCGAGEOMETRICSPACE CGA over a canonical Minkowski space and its Euclidean base space.
            obj@nuga.geometry.CGaGeometricSpaceCore(varargin{:});
        end

        function s = toString(obj)
            %TOSTRING Python repr: CanonicalCGaGeometricSpace(n=<n>).
            s = sprintf('CanonicalCGaGeometricSpace(n=%d)', obj.EuclideanSpaceBase.Dimensions);
        end

        function disp(obj)
            %DISP Print toString.
            if isscalar(obj)
                fprintf('%s\n', obj.toString());
            else
                builtin('disp', obj);
            end
        end
    end
end
