classdef (Hidden) CGaComparisonWittBackend < nuga.validations.CGaComparisonBackend
    %CGACOMPARISONWITTBACKEND Comparison adapter over the Witt CGA space (port of the private _WittBackend).
    %   The Witt layout is (e_o, -e_inf, e_1, ..., e_n). With e_o = (e_- - e_+)/2 and
    %   e_inf = e_+ + e_-, a Witt vector (a, b, x) has canonical coordinates
    %   (x, -a/2 - b, a/2 - b), and a canonical vector (x, p, m) has Witt coordinates
    %   (m - p, -(p + m)/2, x). ToCanonical / FromCanonical hold these maps as matrices.
    %
    %   Internal helper of nuga.validations.CGaImplementationComparisonEvaluator (Hidden class).

    properties (Constant)
        EuclideanOffset = 2     % Python EUCLIDEAN_OFFSET: Euclidean coordinate i (1-based) is row EuclideanOffset + i
    end

    properties (Hidden, SetAccess = protected)
        CanonicalMinkowski      % the canonical Minkowski space (Python _canonical_minkowski)
        ToCanonical             % Witt -> canonical coordinate matrix (Python _to_canonical)
        FromCanonical           % canonical -> Witt coordinate matrix (Python _from_canonical)
    end

    methods
        function obj = CGaComparisonWittBackend(space, canonicalMinkowski)
            %CGACOMPARISONWITTBACKEND Adapter over a Witt CGA space; canonicalMinkowski receives toCanonicalBlade.
            obj@nuga.validations.CGaComparisonBackend(space);
            obj.Name = 'Witt';
            obj.CanonicalMinkowski = canonicalMinkowski;
            dim = space.MinkowskiSpaceBase.Dimensions;
            eye_ = eye(dim);
            obj.ToCanonical = zeros(dim, dim);
            obj.FromCanonical = zeros(dim, dim);
            for j = 1:dim
                obj.ToCanonical(:, j) = obj.toCanonicalVector(eye_(:, j));
            end
            for j = 1:dim
                obj.FromCanonical(:, j) = obj.fromCanonicalVector(eye_(:, j));
            end
        end

        function result = toCanonicalVector(obj, v)
            %TOCANONICALVECTOR (a, b, x) -> (x, -a/2 - b, a/2 - b).
            v = v(:);
            n = numel(v) - obj.EuclideanOffset;
            result = zeros(n + 2, 1);
            result(1:n) = v(obj.EuclideanOffset + 1:end);
            a = v(1);
            b = v(2);
            result(n + 1) = -0.5 * a - b;
            result(n + 2) = 0.5 * a - b;
        end

        function result = fromCanonicalVector(obj, v)
            %FROMCANONICALVECTOR (x, e_+, e_-) -> (e_- - e_+, -(e_+ + e_-)/2, x).
            v = v(:);
            n = numel(v) - 2;
            result = zeros(n + 2, 1);
            ePlus = v(n + 1);
            eMinus = v(n + 2);
            result(1) = eMinus - ePlus;
            result(2) = -0.5 * (ePlus + eMinus);
            result(obj.EuclideanOffset + 1:end) = v(1:n);
        end

        function x = toEuclidean(obj, conformal)
            %TOEUCLIDEAN conformal(3:end) / conformal(1).
            x = conformal(obj.EuclideanOffset + 1:end) / conformal(1);
        end

        function b = toCanonicalBlade(obj, blade)
            %TOCANONICALBLADE The blade with its basis mapped to canonical coordinates (same weight).
            b = obj.CanonicalMinkowski.subspace(obj.ToCanonical * blade.BasisMatrix, blade.Weight, false);
        end

        function m = canonicalSimilarityMatrix(obj, versor)
            %CANONICALSIMILARITYMATRIX ToCanonical * versor.getSimilarityMatrix() * FromCanonical.
            m = obj.ToCanonical * versor.getSimilarityMatrix() * obj.FromCanonical;
        end
    end
end
