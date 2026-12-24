classdef WittBivector < nuga.QuadraticBivector
    %WITTBIVECTOR A bivector of a Witt quadratic space (hyperbolic pairs plus a diagonal tail).
    %   Port of nuga.bivectors.witt.WittBivector: the blades come from the canonical bivector
    %   H'*C*H of the Hadamard canonical space, mapped back with H.
    %   decomposeToBlades (and its aliases) return a 1 x k cell array of weighted 2-blades.

    properties (Hidden, Transient, SetAccess = protected)
        BladesCache = []   % [] until computed, then a (possibly empty) cell array
    end

    methods
        function obj = WittBivector(varargin)
            %WITTBIVECTOR Bivector of a Witt space from a (nearly) skew coefficient matrix.
            obj@nuga.QuadraticBivector(varargin{:});
        end

        function out = decomposeToBlades(obj)
            %DECOMPOSETOBLADES Blades of the canonical bivector mapped back to this space (cached; cell array).
            if ~iscell(obj.BladesCache)
                obj.BladesCache = obj.computeBlades();
            end
            out = obj.BladesCache;
        end

        function out = getInvariantSubspaces(obj)
            %GETINVARIANTSUBSPACES Alias of decomposeToBlades.
            out = obj.decomposeToBlades();
        end

        function out = getCommutingSubspaces(obj)
            %GETCOMMUTINGSUBSPACES Alias of decomposeToBlades.
            out = obj.decomposeToBlades();
        end
    end

    methods (Hidden)
        function invalidateCaches(obj)
            %INVALIDATECACHES Also drop the cached blades.
            invalidateCaches@nuga.QuadraticBivector(obj);
            obj.BladesCache = [];
        end

        function b = toCanonicalBivector(obj)
            %TOCANONICALBIVECTOR The bivector H'*C*H of the Hadamard canonical space.
            sp = obj.BaseSpace;
            b = sp.CanonicalSpace.bivectorFromCoefficientsMatrix(sp.mapMatrixToCanonical(obj.CoefficientsMatrix));
        end

        function blades = computeBlades(obj)
            %COMPUTEBLADES Canonical blades with their bases mapped back by H (cell array).
            sp = obj.BaseSpace;
            canonicalBlades = obj.toCanonicalBivector().decomposeToBlades();
            blades = cell(1, numel(canonicalBlades));
            for i = 1:numel(canonicalBlades)
                canonicalBlade = canonicalBlades{i};
                basis = sp.mapColumnVectorsFromCanonical(canonicalBlade.BasisMatrix);
                blades{i} = sp.subspace(basis, canonicalBlade.Weight, false);
            end
        end
    end
end
