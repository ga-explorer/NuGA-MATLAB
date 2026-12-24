classdef AffineSubspace < handle
    %AFFINESUBSPACE A Euclidean linear subspace shifted by an origin: A = { origin + v | v in LinearSubspaceBase }.
    %   Port of nuga.geometry.affine.AffineSubspace. The linear part is a
    %   nuga.EuclideanSubspace; it holds the basis (tangent vectors) and the weight.
    %
    %   a = nuga.geometry.AffineSubspace(origin, linearSubspaceBase)
    %   a = nuga.geometry.AffineSubspace.createFromPoints(metric, points, subspaceDimension)
    %
    %   Points are columns of a matrix or a cell array of vectors; vectors are returned as
    %   columns. intersection returns [] (Python None) for parallel or skew subspaces.

    properties (SetAccess = protected)
        Origin               % origin (n x 1)
        LinearSubspaceBase   % the linear part (nuga.EuclideanSubspace)
    end

    properties (Dependent)
        BaseSpaceBase        % LinearSubspaceBase.BaseSpace
        AmbientDimension     % numel(Origin)
        SubspaceDimension    % LinearSubspaceBase.SubspaceDimensions
    end

    methods (Static)
        function a = createFromPoints(metric, points, subspaceDimension)
            %CREATEFROMPOINTS Affine PCA: the centroid is the origin and the SVD of the centred points gives the directions.
            pts = nuga.geometry.AffineSubspace.pointColumns(points);
            if isempty(pts)
                error('nuga:ValueError', 'Point set cannot be empty.');
            end
            centroid = sum(pts, 2) / size(pts, 2);
            centered = pts - centroid;
            linear = nuga.EuclideanSubspace.fromPoints(metric, centered, subspaceDimension);
            a = nuga.geometry.AffineSubspace(centroid, linear);
        end
    end

    methods
        function obj = AffineSubspace(origin, linearSubspaceBase)
            %AFFINESUBSPACE Affine subspace through origin with the linear part linearSubspaceBase.
            origin = nuga.geometry.Vectors.vec(origin);
            if size(origin, 1) ~= linearSubspaceBase.SpaceDimensions
                error('nuga:ValueError', 'Origin dimension must match subspace ambient dimension.');
            end
            obj.Origin = origin;
            obj.LinearSubspaceBase = linearSubspaceBase;
        end

        % ------------------------------------------------------------ properties
        function s = get.BaseSpaceBase(obj)
            s = obj.LinearSubspaceBase.BaseSpace;
        end

        function n = get.AmbientDimension(obj)
            n = size(obj.Origin, 1);
        end

        function k = get.SubspaceDimension(obj)
            k = obj.LinearSubspaceBase.SubspaceDimensions;
        end

        % ------------------------------------------------- coordinate conversions
        function x = toLocalCoordinates(obj, worldPoint)
            %TOLOCALCOORDINATES Coordinates of worldPoint - Origin in the orthonormal basis.
            x = obj.LinearSubspaceBase.toLocalCoordinates(nuga.geometry.Vectors.vec(worldPoint) - obj.Origin);
        end

        function p = toGlobalCoordinates(obj, localVector)
            %TOGLOBALCOORDINATES Origin + Q * localVector.
            p = obj.Origin + obj.LinearSubspaceBase.toWorldCoordinates(nuga.geometry.Vectors.vec(localVector));
        end

        % ------------------------------------------- projections and containment
        function p = project(obj, point)
            %PROJECT Orthogonal projection of a point onto the affine subspace.
            p = obj.Origin + obj.LinearSubspaceBase.projectVector(nuga.geometry.Vectors.vec(point) - obj.Origin);
        end

        function d = distanceTo(obj, other)
            %DISTANCETO Distance to a point (vector) or the gap to another nuga.geometry.AffineSubspace.
            if isa(other, 'nuga.geometry.AffineSubspace')
                diff = other.Origin - obj.Origin;
                u = obj.LinearSubspaceBase.union(other.LinearSubspaceBase);
                d = norm(u.rejectVector(diff));
                return;
            end
            p = nuga.geometry.Vectors.vec(other);
            d = norm(p - obj.project(p));
        end

        function tf = contains(obj, point)
            %CONTAINS True when the distance to the point is below Tolerances.Geometric.
            tf = obj.distanceTo(point) < obj.LinearSubspaceBase.Tolerances.Geometric;
        end

        % ----------------------------------------- intersections and relations
        function r = intersection(obj, other)
            %INTERSECTION The common affine subspace, or [] (Python None) when the two are parallel or skew.
            tol = obj.LinearSubspaceBase.Tolerances.Geometric;
            dimA = obj.SubspaceDimension;
            sysMatrix = [obj.LinearSubspaceBase.getBasisMatrix(), -other.LinearSubspaceBase.getBasisMatrix()];
            rhs = other.Origin - obj.Origin;
            [u, sm, v] = svd(sysMatrix);
            s = nuga.GrassmannSubspace.diagOf(sm);
            sInv = zeros(size(sysMatrix, 2), size(sysMatrix, 1));
            if ~isempty(s)
                rankTol = tol * s(1);
                for i = 1:numel(s)
                    if s(i) > rankTol
                        sInv(i, i) = 1.0 / s(i);
                    end
                end
            end
            solution = v * sInv * u.' * rhs;
            x1 = obj.toGlobalCoordinates(solution(1:dimA));
            if other.distanceTo(x1) > tol
                r = [];
                return;
            end
            r = nuga.geometry.AffineSubspace(x1, obj.LinearSubspaceBase.intersection(other.LinearSubspaceBase));
        end

        % ------------------------------------------------------ transformations
        function r = translate(obj, translation)
            %TRANSLATE The same subspace with its origin moved by translation.
            r = nuga.geometry.AffineSubspace(obj.Origin + nuga.geometry.Vectors.vec(translation), obj.LinearSubspaceBase);
        end

        function r = transform(obj, rotation, translation)
            %TRANSFORM Image under x -> rotation * x + translation (the linear part is mapped by rotation).
            rot = double(rotation);
            r = nuga.geometry.AffineSubspace(rot * obj.Origin + nuga.geometry.Vectors.vec(translation), ...
                obj.LinearSubspaceBase.mapUsing(rot));
        end

        function r = join(obj, other)
            %JOIN Affine hull: directions of both plus the vector joining the origins; keeps this origin.
            vectors = [obj.LinearSubspaceBase.basisVectors(), other.LinearSubspaceBase.basisVectors(), ...
                other.Origin - obj.Origin];
            newLinear = nuga.EuclideanSubspace.fromVectors(obj.BaseSpaceBase, vectors);
            r = nuga.geometry.AffineSubspace(obj.Origin, newLinear);
        end

        function p = projectClamped(obj, point, minLocal, maxLocal)
            %PROJECTCLAMPED Projection with its local coordinates clamped to [minLocal, maxLocal].
            local = double(obj.toLocalCoordinates(point));
            for i = 1:size(local, 1)
                if local(i) < minLocal(i)
                    local(i) = minLocal(i);
                elseif local(i) > maxLocal(i)
                    local(i) = maxLocal(i);
                end
            end
            p = obj.toGlobalCoordinates(local);
        end

        function r = hodgeDual(obj)
            %HODGEDUAL The normal space through the same origin.
            if obj.LinearSubspaceBase.SubspaceDimensions >= obj.AmbientDimension
                error('nuga:RuntimeError', 'Cannot compute dual of a full-rank space (it is empty).');
            end
            r = nuga.geometry.AffineSubspace(obj.Origin, obj.LinearSubspaceBase.gaDual());
        end

        function tf = isParallelTo(obj, other, angleToleranceRadians)
            %ISPARALLELTO Largest principal angle below angleToleranceRadians (default 1e-5).
            if nargin < 3
                angleToleranceRadians = 1e-5;
            end
            tf = obj.LinearSubspaceBase.getMaxPrincipalAngle(other.LinearSubspaceBase) < angleToleranceRadians;
        end

        function tf = isOrthogonalTo(obj, other, angleToleranceRadians)
            %ISORTHOGONALTO Smallest principal angle within angleToleranceRadians (default 1e-5) of pi/2.
            if nargin < 3
                angleToleranceRadians = 1e-5;
            end
            tf = abs(obj.LinearSubspaceBase.getMinPrincipalAngle(other.LinearSubspaceBase) - pi / 2.0) < angleToleranceRadians;
        end

        % ------------------------------------------------------------------ text
        function s = toString(obj)
            %TOSTRING Python repr, e.g. 'AffineSubspace(origin=[1.0, 2.0], dim=1)'.
            items = arrayfun(@nuga.PlaneExponential.pyFloatRepr, obj.Origin(:).', 'UniformOutput', false);
            s = sprintf('AffineSubspace(origin=[%s], dim=%d)', strjoin(items, ', '), obj.SubspaceDimension);
        end

        function disp(obj)
            %DISP Print toString.
            disp(obj.toString());
        end
    end

    methods (Static, Hidden)
        function m = pointColumns(points)
            %POINTCOLUMNS Points (matrix columns or a cell array of vectors) as an n x k matrix.
            if iscell(points)
                cols = cellfun(@(p) nuga.geometry.Vectors.vec(p), points(:).', 'UniformOutput', false);
                m = [cols{:}];
            else
                m = double(points);
            end
        end
    end
end
