classdef (Hidden) CGaComparisonCanonicalBackend < nuga.validations.CGaComparisonBackend
    %CGACOMPARISONCANONICALBACKEND Comparison adapter over the canonical CGA space (port of the private _CanonicalBackend).
    %   The canonical layout is the reference layout: the coordinate conversions are identities,
    %   and a conformal point (x, e_+, e_-) has the Euclidean part x / (e_- - e_+).
    %
    %   Internal helper of nuga.validations.CGaImplementationComparisonEvaluator (Hidden class).

    methods
        function obj = CGaComparisonCanonicalBackend(space)
            %CGACOMPARISONCANONICALBACKEND Adapter over a nuga.geometry.CanonicalCGaGeometricSpace.
            obj@nuga.validations.CGaComparisonBackend(space);
            obj.Name = 'Canonical';
        end

        function v = toCanonicalVector(obj, v) %#ok<INUSL>
            %TOCANONICALVECTOR Identity.
        end

        function v = fromCanonicalVector(obj, v) %#ok<INUSL>
            %FROMCANONICALVECTOR Identity.
        end

        function x = toEuclidean(obj, conformal) %#ok<INUSL>
            %TOEUCLIDEAN conformal(1:n) / (conformal(n + 2) - conformal(n + 1)).
            dim = numel(conformal);
            w = conformal(dim) - conformal(dim - 1);
            x = conformal(1:dim - 2) / w;
        end

        function b = toCanonicalBlade(obj, blade) %#ok<INUSL>
            %TOCANONICALBLADE Identity.
            b = blade;
        end

        function m = canonicalSimilarityMatrix(obj, versor) %#ok<INUSL>
            %CANONICALSIMILARITYMATRIX versor.getSimilarityMatrix().
            m = versor.getSimilarityMatrix();
        end
    end
end
