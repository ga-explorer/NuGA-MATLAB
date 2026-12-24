classdef EuclideanBivector < nuga.QuadraticBivector
    %EUCLIDEANBIVECTOR A bivector of a Euclidean quadratic space (L = C).
    %   Port of nuga.bivectors.euclidean.EuclideanBivector. The invariant planes come from
    %   the real Schur form of C (CanonicalPlaneList, a struct array with fields U1, U2 and
    %   W > 0, as nuga.kernels.Linalg.skewPlanes returns them).
    %
    %   The Python helper class SchurReduction is a struct with fields Q (orthogonal n x n,
    %   plane pairs first, then an orthonormal basis of the kernel) and Rates (plane weights,
    %   column vector); its methods are the Static, Hidden methods schurApplyForwardToVector
    %   and schurApplyInverseToVector.

    properties (Dependent)
        CanonicalPlaneList   % canonical (Schur) planes, struct array U1, U2, W (W > 0), cached
    end

    properties (Hidden, Transient, SetAccess = protected)
        PlanesCache = []   % [] until computed, then a (possibly empty) struct array
        SchurCache = []    % [] until computed, then the SchurReduction struct
    end

    methods
        function obj = EuclideanBivector(varargin)
            %EUCLIDEANBIVECTOR Bivector of a Euclidean space from a (nearly) skew coefficient matrix.
            obj@nuga.QuadraticBivector(varargin{:});
        end

        function planes = get.CanonicalPlaneList(obj)
            % SkewSymmetricPlanes.Decompose of C
            if ~isstruct(obj.PlanesCache)
                obj.PlanesCache = nuga.kernels.Linalg.skewPlanes(obj.CoefficientsMatrix);
            end
            planes = obj.PlanesCache;
        end

        function sr = getSchurReduction(obj)
            %GETSCHURREDUCTION Cached real Schur reduction C = Q*T*Q' (struct Q, Rates; C# GetSchurReduction).
            if ~isstruct(obj.SchurCache)
                obj.SchurCache = nuga.EuclideanBivector.schurReduction(obj.CanonicalPlaneList, obj.Dimensions);
            end
            sr = obj.SchurCache;
        end

        function [sgn, logAbs] = pfaffian(obj)
            %PFAFFIAN [sign, log|Pf C|]; Euclidean override: only an exactly zero pivot column makes it zero.
            if mod(obj.Dimensions, 2) == 1
                sgn = 0;
                logAbs = -Inf;
                return;
            end
            [sgn, logAbs] = nuga.GrassmannBivector.pfaffianInternal(obj.CoefficientsMatrix, 0.0);
        end

        function tf = isSimpleBladeDeterministic(obj, tolerance)
            %ISSIMPLEBLADEDETERMINISTIC At most one plane weight above tolerance*max weight (default Zero).
            planes = obj.CanonicalPlaneList;
            if numel(planes) <= 1
                tf = true;
                return;
            end
            w = [planes.W];
            maxW = max(w);
            if nargin < 2 || isempty(tolerance)
                tolerance = obj.Tolerances.Zero;
            end
            thr = tolerance * maxW;
            tf = sum(w > thr) <= 1;
        end

        function out = getCommutingSubspaces(obj)
            %GETCOMMUTINGSUBSPACES The canonical planes as weighted 2-blades (cell array).
            out = obj.enumerateCanonicalPlanes();
        end

        function out = getInvariantSubspaces(obj)
            %GETINVARIANTSUBSPACES The canonical planes as weighted 2-blades (cell array).
            out = obj.enumerateCanonicalPlanes();
        end

        function out = decomposeToBlades(obj)
            %DECOMPOSETOBLADES The canonical planes as weighted 2-blades (cell array).
            out = obj.enumerateCanonicalPlanes();
        end

        function r = applyExponentialClosedForm(obj, t, vector)
            %APPLYEXPONENTIALCLOSEDFORM exp(t*L)*v from the canonical planes.
            v = nuga.QuadraticBivector.toFloatVector(vector);
            if numel(v) ~= obj.Dimensions
                error('nuga:ValueError', 'Vector dimensions must match the space dimensions.');
            end
            planes = obj.CanonicalPlaneList;
            for p = 1:numel(planes)
                planes(p).W = t * planes(p).W;
            end
            r = nuga.kernels.Linalg.expMatrixFromSkewPlanes(planes, obj.Dimensions) * v;
        end
    end

    methods (Hidden)
        function invalidateCaches(obj)
            %INVALIDATECACHES Also drop the canonical planes and the Schur reduction.
            invalidateCaches@nuga.QuadraticBivector(obj);
            obj.PlanesCache = [];
            obj.SchurCache = [];
        end

        function out = enumerateCanonicalPlanes(obj)
            %ENUMERATECANONICALPLANES The canonical planes as subspaces weighted by W (cell array).
            planes = obj.CanonicalPlaneList;
            out = cell(1, numel(planes));
            for p = 1:numel(planes)
                out{p} = obj.BaseSpace.subspace([planes(p).U1, planes(p).U2], planes(p).W, true);
            end
        end
    end

    methods (Static, Hidden)
        function sr = schurReduction(planes, n)
            %SCHURREDUCTION SchurReduction(planes, n): struct Q (plane frame completed by the kernel), Rates.
            k = numel(planes);
            q = zeros(n, 2 * k);
            for p = 1:k
                q(:, 2 * p - 1) = planes(p).U1;
                q(:, 2 * p) = planes(p).U2;
            end
            if size(q, 2) < n
                % orthonormal completion of the plane frame (kernel of C)
                [u, ~, ~] = svd(eye(n) - q * q.');
                q = [q, u(:, 1:n - size(q, 2))];
            end
            rates = zeros(k, 1);
            for p = 1:k
                rates(p) = planes(p).W;
            end
            sr = struct('Q', q, 'Rates', rates);
        end

        function x = schurApplyForwardToVector(sr, v)
            %SCHURAPPLYFORWARDTOVECTOR Schur coordinates Q'*v (SchurReduction.apply_forward_to_vector).
            x = sr.Q.' * nuga.kernels.Utils.asVector(v);
        end

        function v = schurApplyInverseToVector(sr, x)
            %SCHURAPPLYINVERSETOVECTOR World coordinates Q*x (SchurReduction.apply_inverse_to_vector).
            v = sr.Q * nuga.kernels.Utils.asVector(x);
        end
    end
end
