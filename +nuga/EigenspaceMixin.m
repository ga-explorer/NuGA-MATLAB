classdef (Abstract) EigenspaceMixin < handle
    %EIGENSPACEMIXIN Schur-based eigenspace drivers (port of EigenspaceMixin, spaces/_factories.py).
    %   Identical in the C# Grassmann and generic spaces. The host provides Tolerances and
    %   subspace(basis, weight, assumeOrthonormal) (from nuga.BladeFactoryMixin). The
    %   spectral helpers are the Static, Hidden methods of nuga.GrassmannSpace.
    %
    %   Eigenspaces are returned as a struct array with fields Eigenvalue (complex
    %   scalar) and Subspace, in the insertion order of the Python dict.

    methods
        function result = getGeneralizedEigenspaces(obj, linearMap)
            %GETGENERALIZEDEIGENSPACES Real generalized eigenspaces of a square matrix.
            %   One entry per eigenvalue cluster (complex pairs give one real invariant
            %   subspace keyed by re + i*im with im > 0).
            a = nuga.kernels.Utils.asMatrix(linearMap);
            n = size(a, 1);
            if size(a, 2) ~= n
                error('nuga:ValueError', 'Matrix must be square');
            end
            result = struct('Eigenvalue', {}, 'Subspace', {});
            if n == 0
                return;
            end
            spec = nuga.GrassmannSpace.analyzeSpectrum(a, obj.Tolerances);
            if spec.ANorm == 0.0
                result(1).Eigenvalue = complex(0.0, 0.0);
                result(1).Subspace = obj.subspace(eye(n), 1.0, true);
                return;
            end
            for cl = 1:spec.ClusterCount
                cluster = nuga.GrassmannSpace.summarizeCluster(spec, cl);
                basis = [];
                if spec.IsBlockDiagonal
                    basis = nuga.GrassmannSpace.schurColumns(spec, cluster);
                elseif cluster.Reorderable
                    lead = nuga.GrassmannSpace.tryLeadingInvariantSubspace(spec, cluster);
                    if ~isempty(lead)
                        basis = lead;
                    end
                end
                if isempty(basis)
                    basis = nuga.GrassmannSpace.generalizedEigenspaceBasis(spec.A, cluster.Re, cluster.Im, cluster.Multiplicity);
                end
                result = obj.addOrMerge(result, complex(cluster.Re, cluster.Im), basis);
            end
        end

        function results = getStandardEigenspaces(obj, linearMap)
            %GETSTANDARDEIGENSPACES Real (standard) eigenspaces of a square matrix.
            %   Clusters whose members are numerically one eigenvalue are kept together;
            %   otherwise each member gets its own eigenspace.
            a = nuga.kernels.Utils.asMatrix(linearMap);
            n = size(a, 1);
            if size(a, 2) ~= n
                error('nuga:ValueError', 'Matrix must be square.');
            end
            results = struct('Eigenvalue', {}, 'Subspace', {});
            if n == 0
                return;
            end
            spec = nuga.GrassmannSpace.analyzeSpectrum(a, obj.Tolerances);
            if spec.ANorm == 0.0
                results(1).Eigenvalue = complex(0.0, 0.0);
                results(1).Subspace = obj.subspace(eye(n), 1.0, true);
                return;
            end
            scale = max(1.0, spec.TScale);
            for cl = 1:spec.ClusterCount
                cluster = nuga.GrassmannSpace.summarizeCluster(spec, cl);
                basis = obj.standardEigenspaceBasis(spec, cluster, scale);
                isSingle = nuga.GrassmannSpace.clusterSpread(spec, cluster) <= 1e-3 * scale;
                if isSingle && size(basis, 2) > 0 && ...
                        nuga.GrassmannSpace.invarianceResidual(spec.A, basis) <= obj.Tolerances.Geometric
                    results = obj.addOrMerge(results, complex(cluster.Re, cluster.Im), basis);
                    continue;
                end
                for s = cluster.Entries
                    e = spec.Entries(s);
                    member = struct('Multiplicity', e.Size, 'Re', e.Re, 'Im', e.Im, ...
                        'Reorderable', false, 'Entries', s);
                    mb = obj.standardEigenspaceBasis(spec, member, scale);
                    if size(mb, 2) > 0
                        results = obj.addOrMerge(results, complex(e.Re, e.Im), mb);
                    end
                end
            end
        end
    end

    methods (Hidden)
        function result = addOrMerge(obj, result, key, basis)
            %ADDORMERGE Add an eigenspace, or merge its basis into the one already stored for key.
            %   Python mutates the dict; here the updated struct array is returned.
            pos = 0;
            if ~isempty(result)
                pos = find([result.Eigenvalue] == key, 1);
                if isempty(pos)
                    pos = 0;
                end
            end
            if pos > 0
                result(pos).Subspace = obj.subspace([result(pos).Subspace.BasisMatrix, basis], 1.0, false);
            else
                pos = numel(result) + 1;
                result(pos).Eigenvalue = complex(real(key), imag(key));
                result(pos).Subspace = obj.subspace(basis, 1.0, true);
            end
        end

        function basis = standardEigenspaceBasis(obj, spec, cluster, scale)
            %STANDARDEIGENSPACEBASIS Orthonormal basis of the eigenspace of one cluster (or one member).
            n = size(spec.A, 1);
            isReal = cluster.Im == 0.0;
            if spec.IsBlockDiagonal
                basis = nuga.GrassmannSpace.schurColumns(spec, cluster);
                return;
            end
            if cluster.Reorderable
                [lead, t11] = nuga.GrassmannSpace.tryLeadingInvariantSubspace(spec, cluster);
                if ~isempty(lead)
                    m = cluster.Multiplicity;
                    shifted = t11 - cluster.Re * eye(m);
                    if isReal
                        p = shifted;
                        threshold = 10.0 * obj.Tolerances.Rank * scale;
                    else
                        p = shifted * shifted + (cluster.Im^2) * eye(m);
                        threshold = 10.0 * obj.Tolerances.Rank * (scale * scale);
                    end
                    basis = lead * nuga.GrassmannSpace.smallNullSpaceBasis(p, threshold);
                    return;
                end
            end
            shiftedMap = spec.A - cluster.Re * eye(n);
            if isReal
                q = shiftedMap;
            else
                q = shiftedMap * shiftedMap + (cluster.Im^2) * eye(n);
            end
            basis = nuga.kernels.Linalg.nullSpaceBasis(q, obj.Tolerances.Rank);
        end
    end
end
